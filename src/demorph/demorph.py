import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common._paths import ARC2FACE_DIR
import argparse
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from arc2face import CLIPTextModelWrapper, image_align, project_face_embs
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    LCMScheduler,
    StableDiffusionControlNetPipeline,
    UNet2DConditionModel,
)
from gdl.datasets.ImageTestDataset import preprocess_for_emoca
from gdl.utils.FaceDetector import FAN
from gdl_apps.EMOCA.utils.load import load_model
from insightface.app import FaceAnalysis
from PIL import Image, ImageOps

from common.const import CACHE_SUBDIR, DEFAULT_DEMORPH_PATH
from common.embeddings import EmbeddingStore, file_fingerprint
from common.utils import (
    add_common_args,
    algorithm_code,
    extracted_dir,
    inv_name,
    morph_pattern,
    original_name,
)

MAX_SEED = np.iinfo(np.int32).max
device = "cuda:0"
dtype = torch.float16

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODELS_DIR = ARC2FACE_DIR / "models"
EMOCA_MODELS_DIR = ARC2FACE_DIR / "external" / "emoca" / "assets" / "EMOCA" / "models"
EMOCA_MODEL_NAME = "EMOCA_v2_lr_mse_20"

# Identity embeddings given to Arc2Face (not the analysis ones: see common/embeddings.py)
ID_MODEL = "antelopev2"
ID_DET_SIZE = 640
MORPH_PAD = 128  # the morph is padded before detection
# Bump when embeddings or pose conditions are computed differently: the cache moves
# to a new folder and old files are never reused.
CACHE_VERSION = 1
POSE_NAMESPACE = f"emoca-{EMOCA_MODEL_NAME}-v{CACHE_VERSION}"

_models = None
_id_stores: dict = {}
_pose_memory: dict = {}


def load_models() -> SimpleNamespace:
    """Load InsightFace, the Arc2Face pipeline and EMOCA once, on first use."""
    global _models
    if _models is not None:
        return _models

    # Face detection and recognition (antelopev2 in <ARC2FACE_DIR>/models)
    app = FaceAnalysis(
        name=ID_MODEL,
        root=str(ARC2FACE_DIR),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(ID_DET_SIZE, ID_DET_SIZE))

    encoder = CLIPTextModelWrapper.from_pretrained(
        str(MODELS_DIR), subfolder="encoder", torch_dtype=dtype
    )
    unet = UNet2DConditionModel.from_pretrained(
        str(MODELS_DIR), subfolder="arc2face", torch_dtype=dtype
    )
    controlnet = ControlNetModel.from_pretrained(
        str(MODELS_DIR), subfolder="controlnet", torch_dtype=dtype
    )
    pipeline = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL,
        text_encoder=encoder,
        unet=unet,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline = pipeline.to(device)

    # LCM LoRA is loaded once and enabled only with --use_lcm
    pipeline.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    pipeline.disable_lora()

    face_detector = FAN()
    emoca_model, _ = load_model(str(EMOCA_MODELS_DIR), EMOCA_MODEL_NAME, "detail")
    emoca_model.to(device)
    emoca_model.eval()

    _models = SimpleNamespace(
        app=app, pipeline=pipeline, face_detector=face_detector, emoca=emoca_model
    )
    return _models


def inverse_slerp(v_morph, v_removed, t=0.5, dot_threshold=0.9995):
    """
    Invert the Arc2Morph slerp: given the morph embedding and the removed subject's
    embedding, return the embedding of the other subject.

    For t = 0.5 the morph is the bisector of the two subjects, so the other subject is
    the reflection of `v_removed` about `v_morph`: 2 * cos(morph, removed) * v_morph - v_removed.
    This is exact for unit vectors (arcface-slerp); for CLIP-encoded tokens it assumes the
    two subjects have the same norm. Nearly collinear vectors use the inverse lerp.

    Only t = 0.5 is implemented for now.
    """
    if t != 0.5:
        raise NotImplementedError("inverse_slerp currently supports only t = 0.5")
    assert v_morph.shape == v_removed.shape, "shapes of v_morph and v_removed must match"

    morph_dir = v_morph / torch.norm(v_morph, dim=-1, keepdim=True)
    removed_dir = v_removed / torch.norm(v_removed, dim=-1, keepdim=True)
    dot = (morph_dir * removed_dir).sum(-1, keepdim=True)

    # NaN means a zero vector; |dot| ~ 1 means collinear vectors: use the inverse lerp
    collinear = dot.isnan() | (dot.abs() > dot_threshold)
    inv_lerp = 2 * v_morph - v_removed
    inv_slerp = 2 * (dot * v_morph) - v_removed
    return torch.where(collinear, inv_lerp, inv_slerp)


def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed


def open_img(path):
    return ImageOps.exif_transpose(Image.open(path))


def _largest_face(faces):
    return max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))


def _detect_id_embedding(path, pad: int) -> np.ndarray:
    """Raw antelopev2 embedding (1 x 512) of the largest face, as Arc2Face expects it."""
    # InsightFace expects BGR; the morph is padded to help detection near the borders
    img = np.array(open_img(path))[:, :, ::-1]
    if pad:
        img = np.pad(img, pad_width=((pad, pad), (pad, pad), (0, 0)), mode="constant")
    faces = load_models().app.get(img)
    if len(faces) == 0:
        raise ValueError(f"Face detection failed on {path}")
    return np.asarray(_largest_face(faces)["embedding"], dtype=np.float32)[None]


def id_embedding(path, pad: int = 0, cache_dir=None) -> np.ndarray:
    """Identity embedding from memory, then <cache_dir>/<method>/, then computed."""
    namespace = f"{ID_MODEL}-det{ID_DET_SIZE}" + (f"-pad{pad}" if pad else "") + f"-v{CACHE_VERSION}"
    key = (namespace, str(cache_dir))
    if key not in _id_stores:
        _id_stores[key] = EmbeddingStore(
            cache_dir, namespace, compute=lambda p: _detect_id_embedding(p, pad)
        )
    return _id_stores[key].get(str(path))


def _to_unit_tensor(emb: np.ndarray):
    t = torch.tensor(emb[0], dtype=dtype)[None].to(device)
    return t / torch.norm(t, dim=1, keepdim=True)


def pose_condition(morphed_path, cache_dir=None):
    """
    EMOCA normal map of the morph (ControlNet condition). It only depends on the morph,
    so it is computed once and reused for every removed subject and pose.
    """
    morphed_path = str(morphed_path)
    if morphed_path in _pose_memory:
        return _pose_memory[morphed_path]

    cache_file = None
    if cache_dir is not None:
        cache_file = (
            Path(cache_dir) / POSE_NAMESPACE
            / f"{Path(morphed_path).stem}_{file_fingerprint(morphed_path)}.png"
        )
    if cache_file is not None and cache_file.is_file():
        cond_img = Image.open(cache_file).convert("RGB")
    else:
        _, cond_img = run_emoca(open_img(morphed_path))
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.tmp.png")
            cond_img.save(tmp)
            os.replace(tmp, cache_file)  # atomic write

    _pose_memory[morphed_path] = cond_img
    return cond_img


def run_emoca(morphed_img):
    """Return the aligned morph and the EMOCA normal map used as ControlNet pose condition."""
    m = load_models()
    bbox, _, landmarks = m.face_detector.run(
        np.array(morphed_img.convert("RGB")), with_landmarks=True
    )
    if len(bbox) == 0:
        raise ValueError("Face detection failed in morphed image!")
    if len(bbox) > 1:
        sizes = [(b[2] - b[0]) * (b[3] - b[1]) for b in bbox]
        lmks = landmarks[np.argmax(sizes)]
    else:
        lmks = landmarks[0]

    ref_img_aligned = image_align(morphed_img.copy(), lmks, output_size=512)
    ref_img_dict = preprocess_for_emoca(ref_img_aligned, m.face_detector)
    ref_img_dict["image"] = ref_img_dict["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        ref_codedict = m.emoca.encode(ref_img_dict, training=False)
        tform = ref_img_dict["tform"].unsqueeze(0).to(device)
        tform = torch.inverse(tform).transpose(1, 2)
        visdict = m.emoca.decode(
            ref_codedict,
            training=False,
            render_orig=True,
            original_image=ref_img_dict["original_image"].unsqueeze(0).to(device),
            tform=tform,
        )

    cond_img = Image.fromarray(
        (
            (visdict["normal_images"][0] * 0.5 + 0.5)
            .clamp(0, 1)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            * 255
        ).astype(np.uint8)
    )
    return ref_img_aligned, cond_img


def generate_image(
    morphed_path,
    remove_path,
    num_steps,
    guidance_scale,
    seed,
    num_images,
    use_lcm,
    interp_mode,
    cache_dir=None,
):
    """
    Generate the face left in `morphed_path` once the subject in `remove_path` is removed.
    With `cache_dir`, identity embeddings and the morph's pose condition are cached there.
    """
    m = load_models()
    pipeline = m.pipeline

    if use_lcm:
        pipeline.scheduler = LCMScheduler.from_config(pipeline.scheduler.config)
        pipeline.enable_lora()
    else:
        pipeline.disable_lora()
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            pipeline.scheduler.config
        )

    print("Getting faces...")
    remove_id_emb = _to_unit_tensor(id_embedding(remove_path, 0, cache_dir))
    morphed_id_emb = _to_unit_tensor(id_embedding(morphed_path, MORPH_PAD, cache_dir))

    print("Projecting face embedding...")
    if interp_mode == "arcface-slerp":
        id_emb = inverse_slerp(morphed_id_emb, remove_id_emb, 0.5)
        id_emb = id_emb / torch.norm(id_emb, dim=1, keepdim=True)
        id_emb_interp = project_face_embs(pipeline, id_emb)
    else:  # encoded-slerp
        remove_id_emb = project_face_embs(pipeline, remove_id_emb)
        morphed_id_emb = project_face_embs(pipeline, morphed_id_emb)
        id_emb_interp = inverse_slerp(morphed_id_emb, remove_id_emb, 0.5)

    print("Getting pose...")
    cond_img = pose_condition(morphed_path, cache_dir)

    generator = torch.Generator(device=device).manual_seed(seed)

    print("Start inference...")
    images = pipeline(
        image=cond_img,
        prompt_embeds=id_emb_interp,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        num_images_per_prompt=num_images,
        generator=generator,
    ).images

    return images[0]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demorphing of Arc2Morph images")
    parser = add_common_args(
        parser,
        DEFAULT_DEMORPH_PATH,
        "Output directory for the generated images",
        with_threshold=False,
    )
    parser.add_argument(
        "--num_steps", type=int, default=25, help="Number of diffusion steps"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=3.0,
        help="Guidance scale for the diffusion model",
    )
    parser.add_argument(
        "--seed", type=int, default=23, help="Random seed for the diffusion model"
    )
    parser.add_argument(
        "--use_lcm", action="store_true", help="Use LCM for latent consistency"
    )
    parser.add_argument(
        "--randomize_seed",
        action="store_true",
        help="Randomize the seed for each image",
    )
    parser.add_argument(
        "--interp_mode",
        choices=["arcface-slerp", "encoded-slerp"],
        default="encoded-slerp",
        help="Interpolation mode used by Arc2Morph",
    )
    parser.add_argument(
        "--pose",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Pose of the removed reference image: 1 => -11, 2 => -12, 3 => -13",
    )
    add_cache_args(parser, "<output>/../embeddings_cache")
    return parser.parse_args(argv)


def add_cache_args(parser, default_help: str) -> None:
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help=f"Cache of identity embeddings and pose conditions (default: {default_help})",
    )
    parser.add_argument(
        "--no_cache", action="store_true", help="Do not read or write the disk cache"
    )


def resolve_cache_dir(args, default: Path):
    if args.no_cache:
        return None
    return Path(args.cache_dir) if args.cache_dir else default


def collect_jobs(morphs_dir, original_dir, algorithm, pose):
    """(morph path, criminal path, accomplice path) for every morph whose originals exist."""
    morph_re = morph_pattern(algorithm)
    jobs = []
    for name in sorted(os.listdir(morphs_dir)):
        m = morph_re.match(name)
        if not m:
            continue
        criminal = os.path.join(original_dir, original_name(m["criminal"], f"1{pose}"))
        accomplice = os.path.join(original_dir, original_name(m["accomplice"], f"1{pose}"))
        if os.path.exists(criminal) and os.path.exists(accomplice):
            jobs.append((os.path.join(morphs_dir, name), criminal, accomplice))
    return jobs


def main(argv=None) -> None:
    args = parse_args(argv)
    algorithm = algorithm_code(args.algorithm)
    out_dir = extracted_dir(args.output, algorithm, args.interp_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = resolve_cache_dir(args, Path(args.output).parent / CACHE_SUBDIR)

    for morphed_path, criminal_path, accomplice_path in collect_jobs(
        args.morphs, args.original, algorithm, args.pose
    ):
        morphed_stem = Path(morphed_path).stem
        # Removing the criminal leaves the accomplice, and vice versa
        for removed_path in (criminal_path, accomplice_path):
            out_path = out_dir / inv_name(morphed_stem, Path(removed_path).stem)
            if out_path.exists():
                continue
            image = generate_image(
                morphed_path,
                removed_path,
                args.num_steps,
                args.guidance_scale,
                randomize_seed_fn(args.seed, args.randomize_seed),
                1,
                args.use_lcm,
                args.interp_mode,
                cache_dir,
            )
            image.save(out_path)


if __name__ == "__main__":
    main()
