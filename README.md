# IMPACT-Seg-Lesion

Lesion detection and interactive lesion segmentation in CT, MR and PET. One network family reads any combination of
1 to 8 co-registered sequences (CT, PET/CT, multi-sequence MR, ...) without being told the modality.

This repository holds the **inference code** and the **KonfAI training configurations** of the two released models,
the IMPACT-Seg-Lesion detector (`detector`) and IMPACT-Seg-Lesion (`interactive`), described in the paper
*IMPACT-Seg-Lesion: From Multimodal Lesion Detection to Promptable 3D Segmentation*.
The weights are on the Hugging Face Hub ([`HCedric/IMPACT-Seg-Lesion`](https://huggingface.co/HCedric/IMPACT-Seg-Lesion))
and are downloaded on first use. The training code (data pipeline, losses, prompt simulation) will follow with the
paper.

| Model | What it does | Training |
| --- | --- | --- |
| `detector` | whole-volume lesion segmentation and lesion-centre heatmap, ranked lesion candidates | [`configs/detection/`](configs/detection): stages 1-3 |
| `interactive` | segments one lesion from a click, a box, three lassos or a scribble, then corrects it with clicks and scribbles | [`configs/interactive/`](configs/interactive): stages 1-2, from the detector |

## Install

```bash
git clone https://github.com/HEMONCedric/IMPACT-Seg-Lesion.git
cd IMPACT-Seg-Lesion
pip install -e ".[hub]"      # hub: download the weights from Hugging Face
python -m unittest discover tests
```

You need Python 3.10 or later and PyTorch 2.1 or later. A GPU is strongly advised; the CPU works but is much slower.

## Inputs

- NIfTI images of one patient, **co-registered**: the same patient position. They may have different grids and fields
  of view. The **first image is the reference**, and every output is written on its grid.
- One modality per image: `CT` (in HU), `PET` (in SUV) or `MR` (any weighting).
- Preprocessing is done for you (`impactseg_lesion.preprocessing`, the same as for training):
  - the other images are resampled onto the reference;
  - the volume is cropped to the body and resampled to 1.5 x 1.5 x 2 mm on an axis-aligned grid;
  - intensities are normalised per modality: CT as HU / 1000 clipped to [-1, 3], PET as log(1 + SUV), MR clipped to
    its 0.5-99.5 percentiles in the body, then z-scored.

  Where a sequence does not cover part of the body, it is treated as absent in that part.

## Detection

```bash
impactseg-lesion detect --images ct.nii.gz pet.nii.gz --modalities CT PET --out results/
```

This writes, on the reference grid:

| File | Content |
| --- | --- |
| `probability.nii.gz` | lesion probability |
| `heat.nii.gz` | lesion-centre heatmap (probability) |
| `lesions.nii.gz` | connected components of probability >= 0.5 (`--threshold`), one label per lesion |
| `lesions.json` | for each component: its volume, its peak probability and the peak's position (RAS mm) |
| `candidates.csv` | ranked lesion candidates: score, position (RAS mm and reference voxel), heat and probability |

Options:
- `--mode` picks where the candidates come from: `union` (the default: heatmap maxima and segmented components
  together), `heat` or `seg`.
- `--flip` adds a left-right mirrored pass.
- Several `--weights` are averaged.

The paper reports the defaults: `union`, no flip.

## Interactive segmentation

### Command line

```bash
impactseg-lesion segment --images t1c.nii.gz flair.nii.gz --modalities MR MR --prompts prompts.json \
                         --out lesion.nii.gz [--probability lesion_prob.nii.gz]
```

The prompts of one lesion, with a prediction after the initial prompts and then after each correction:

```json
{
  "space": "world",
  "clicks": [[12.5, -40.0, 88.0]],
  "corrections": [
    {"click": [20.0, -38.5, 88.0], "positive": false},
    {"scribble": [[10.0, -45.0, 90.0], [14.0, -41.0, 90.0], [15.0, -36.0, 90.0]], "positive": true}
  ]
}
```

To segment several lesions in one run, give a list. The images are preprocessed once, and `--out` becomes a label map
in which lesion k has the value k (a voxel claimed by two lesions goes to the more probable one):

```json
{
  "space": "world",
  "lesions": [
    {"box": [[-20.0, 31.0, 112.0], [4.5, 55.0, 112.0]]},
    {"lassos": {"point": [60.0, 10.0, -35.0],
                "axial":    [[52.0, 2.0, -35.0], [68.0, 2.0, -35.0], [68.0, 18.0, -35.0], [52.0, 18.0, -35.0]],
                "coronal":  [[52.0, 10.0, -43.0], [68.0, 10.0, -43.0], [68.0, 10.0, -27.0], [52.0, 10.0, -27.0]],
                "sagittal": [[60.0, 2.0, -43.0], [60.0, 18.0, -43.0], [60.0, 18.0, -27.0], [60.0, 2.0, -27.0]]}},
    {"scribbles": [[[-80.0, -5.0, 20.0], [-74.0, -1.0, 20.0], [-69.0, 4.0, 20.0]]],
     "corrections": [{"click": [-66.0, 6.0, 20.0], "positive": false}]}
  ]
}
```

| Key | Prompt |
| --- | --- |
| `clicks`, `negative_clicks` | points (balls of 2 mm) |
| `box` | two opposite corners; give both the same coordinate along one axis for a 2D box on that slice (the same z for an axial box, the same y or x for a coronal or sagittal one, as drawn in a viewer); the part outside the image is dropped |
| `lassos` | `point` and three closed polygons, on the axial, coronal and sagittal planes through it |
| `scribbles`, `negative_scribbles` | polylines, drawn one voxel thick |
| `corrections` | applied one at a time: `{"click": p, "positive": bool}` or `{"scribble": [p, ...], "positive": bool}` |

Coordinates can be given in three spaces:
- `"world"` (the default): RAS millimetres, as in NIfTI;
- `"voxel"`: (i, j, k) indices of the reference image;
- `"grid"`: (z, y, x) indices of the network's grid.

A lesion entry may set its own `"space"`.

### Python

A session encodes the images once and decodes once per interaction: about 0.1 s for the first prediction and 0.05 s
for each correction on a GPU.

```python
import impactseg_lesion as isl

volume = isl.load(["ct.nii.gz", "pet.nii.gz"], ["CT", "PET"])
net = isl.load_network("interactive", "cuda")
session = isl.InteractiveSession(volume, net)

zyx = volume.world_to_voxel([12.5, -40.0, 88.0]).round().astype(int)
session.add_click(zyx)                       # or set_box, set_lassos, add_scribble
session.predict()
session.add_click(zyx + [0, 6, 0], positive=False)
session.predict()
volume.save(session.mask.astype("uint8"), "lesion.nii.gz", order=0, dtype="uint8")
session.reset()                              # next lesion, same volume
```

For detection, `heat, prob = isl.infer(volume, isl.load_network("detector", "cuda"))` returns the heatmap and
the probability, then `isl.candidates(heat, prob)` gives the candidates and `isl.lesions(prob)` the components.

### Good to know

These points come from the paper's evaluation.

- **Which prompt.**
  - Three lassos give the most accurate masks, then a box, then a scribble or a click.
  - Place corrections on the largest error, as in training and evaluation: positive where the lesion was missed,
    negative where the mask spills over.
  - Negative clicks placed at fixed spots around the lesion, away from any error, do not help.
- **Planes.** Boxes, scribbles and corrections can be drawn on axial, coronal or sagittal slices (since 0.3.0; the
  0.2.0 model was trained on axial ones only and returned empty masks from coronal 2D boxes).
- **Scribbles.** Draw the stroke along the lesion's long axis, over most of its length. The model reads the stroke's
  length as a hint of the lesion's size, so a short stroke on a large lesion can give an undersized mask.
- **Large lesions.**
  - The network sees one block around the prompts: their extent plus 20 mm on each side. The block is the smallest of
    64 x 160 x 160, 96 x 192 x 192 or 128 x 256 x 256 voxels that holds it (multiples of 32 beyond that).
  - A click alone therefore covers 13 x 24 x 24 cm around it. For a larger lesion, use a box or lassos, or add a
    prompt farther out: a prompt outside the block moves the block, and the new block also holds the current mask.
- **Sequences.**
  - Give the PET whenever you have one: the PET carries most of the PET/CT result, and the CT alone does much worse.
  - On brain metastases, T2 or FLAIR next to the T1c still pulls the interactive model into the surrounding oedema,
    less since 0.3.0. To segment the enhancing lesion, give the T1c alone. The detector, in contrast, does best with every sequence.
- **Lassos.**
  - Within a tolerance of each lasso's contour, the lasso is treated as imprecise and snapped onto the lesion's edge.
    The tolerance is 20 % of the cross-section's equivalent diameter, between 2 and 6 mm.
  - Beyond the tolerance, the lasso is taken as deliberate and kept on the drawn plane (`--no-respect-lassos` turns
    this off).
  - The planes are those of the network's axis-aligned grid through the point.
- **Previous mask.** After each prediction, the mask becomes a prompt for the next one. `session.set_mask()` replaces
  it, for example with a mask the user edited.

## Speed

Measured on an NVIDIA Quadro RTX 8000 (float16):

| Case | Preprocessing | Detection | Interactive (first / each correction) |
| --- | --- | --- | --- |
| abdominal CT, 3 phases, 6 M voxels | 2 s | 1.5 s | 0.11 s / 0.05 s |
| breast MR, 5 sequences, 3 M voxels | 10 s | 1 s | 0.14 s / 0.05 s |
| PET/CT + 2 MR, limbs and trunk, 19 M voxels | 12 s | 2 s | 0.12 s / 0.06 s |

Peak GPU memory is under 3 GiB for detection and 1.5 GiB for interactive segmentation.

## Weights

`--weights` (and `impactseg_lesion.load_network`) takes any of:
- a released name, `detector` or `interactive`, downloaded from the Hugging Face repository
  `HCedric/IMPACT-Seg-Lesion` (or the one in `IMPACTSEG_LESION_HF_REPO`);
- a `hf://<user>/<repo>/<file>` path;
- a local file: a release file, a KonfAI checkpoint or a bare state dict.

The architecture is read from the weights. Release files hold tensors and plain values only, and load with
`torch.load(weights_only=True)`. `impactseg-lesion export <checkpoint> <release.pt>` writes a release file.

Versions of the weights are tagged in the Hugging Face repository. The `interactive` model of release 0.2.0 stays
available at the revision `v0.2.0`:

```bash
hf download HCedric/IMPACT-Seg-Lesion interactive.pt --revision v0.2.0 --local-dir weights_0.2.0
impactseg-lesion segment ... --weights weights_0.2.0/interactive.pt
```

Release 0.4.0 renames the project from IMPACT-OncoRep to IMPACT-Seg-Lesion (package `impactseg-lesion`, module
`impactseg_lesion`, command `impactseg-lesion`; previously `impact-oncorep`, `oncorep` and `oncorep`). Its weights are
those of 0.3.0, unchanged; release files written by earlier versions still load.

## Training

These are the KonfAI configurations exactly as the runs used them (internal paths replaced by `./store`):

1. Detector:
   - [stage 1](configs/detection/stage1_adamw.yml): from scratch, AdamW, epochs 0-1000;
   - [stage 2](configs/detection/stage2_sgd.yml): SGD, epochs 1000-2000;
   - [stage 3](configs/detection/stage3_finetune.yml): 150 epochs of fine-tuning on the training data extended with
     further sources, with MR augmentations and single-sequence blocks. **Released `detector`: the EMA of epoch 150.**
2. Interactive, from the released detector:
   - [stage 1](configs/interactive/stage1_lassos.yml): three-lasso sessions, 200 epochs;
   - [stage 2](configs/interactive/stage2_clicks_boxes_scribbles.yml): click, box and scribble sessions on any plane,
     sessions from imported masks, up to six simulated corrections, lesion magnification against a size prior,
     cone-beam CT degradations; 300 epochs from stage 1's EMA of epoch 200. **Released `interactive` (0.3.0): the EMA
     of epoch 300.**

## Method in short

- **Network** (`impactseg_lesion/model.py`):
  - Each present sequence goes alone through one shared 3D residual encoder: the nnU-Net ResEnc layout, 6 stages of
    16-160 channels.
  - At every stage, the sequences' features are pooled by mean and max, then projected back. The network therefore
    accepts any number and order of sequences.
  - One U-Net decoder outputs 2 segmentation logits and 1 lesion-centre heatmap logit.
  - Size: 27.1 M parameters, 30.7 M with the prompt encoder.
- **Detector**: trained on blocks of 64 x 160 x 160 voxels, with batches of 4. The losses:
  - segmentation: Dice + cross-entropy, a per-lesion Dice and deep supervision;
  - a CenterNet heatmap;
  - a false-positive loss far from the lesions.

  Hard negatives and hard positives are mined during training.
- **Interactive**:
  - A prompt encoder adds the prompts' features to the image features of every stage, through gates that start at 0.
    Training therefore starts from the detector's behaviour.
  - Prompt channels: lasso, lasso validity, positive clicks, box, negative clicks, previous mask, positive scribbles
    and negative scribbles.
  - Corrections are simulated from the network's own predictions during training, as in SAM and nnInteractive.

## Repository

```
impactseg_lesion/
  model.py           FusionUNet (plain PyTorch)
  preprocessing.py   NIfTI -> network grid and back
  detection.py       sliding-window inference, candidates, lesion components
  prompts.py         lassos, clicks, boxes, scribbles -> prompt channels; the lasso contract
  interactive.py     InteractiveSession
  weights.py         weight loading, Hugging Face download, release export
  cli.py             impactseg-lesion detect | segment | export
configs/             KonfAI training configurations, exactly as run
tests/               python -m unittest discover tests
```

## Licence

- The code and the training configurations in this repository are released under the Apache License 2.0
  ([LICENSE](LICENSE)).
- The weights (`detector`, `interactive`, on the Hugging Face Hub) are released under CC BY-NC-SA 4.0
  (non-commercial, share-alike), because several training datasets are licensed for non-commercial use only and some
  with share-alike terms; the licence of each training dataset is listed in the paper (Table S1).

## Citation

C. Hémon et al., *IMPACT-Seg-Lesion: From Multimodal Lesion Detection to Promptable 3D Segmentation*, in
preparation.
