# IMPACT-OncoRep

Lesion detection and interactive lesion segmentation in CT, MR and PET with one network family that reads any
combination of 1 to 8 co-registered sequences (CT, PET/CT, multi-sequence MR, ...), without being told the modality.

This first release holds the **inference code** and the **KonfAI training configurations** of the three models.
The weights will be published on the Hugging Face Hub; the training code (data pipeline, losses, prompt simulation)
and the results will follow once training is finished.

| Model | What it does | Configuration | Status |
| --- | --- | --- | --- |
| `detector` | whole-volume lesion segmentation and lesion-centre heatmap | [`configs/detection/stage1_adamw.yml`](configs/detection/stage1_adamw.yml) then [`stage2_sgd.yml`](configs/detection/stage2_sgd.yml) | trained |
| `interactive-v1` | rebuilds one lesion in 3D from three orthogonal lassos | [`configs/interactive/v1_lassos.yml`](configs/interactive/v1_lassos.yml) | training |
| `interactive-v2` | designates a lesion with a click, a box or a scribble, then corrects it with clicks and scribbles; continues a v1 session | [`configs/interactive/v2_clicks_boxes_scribbles.yml`](configs/interactive/v2_clicks_boxes_scribbles.yml) | training |

## Install

```bash
git clone https://github.com/HEMONCedric/IMPACT-OncoRep.git
cd IMPACT-OncoRep
pip install -e ".[hub]"      # hub: download the weights from Hugging Face
```

Python 3.10 or later, PyTorch 2.1 or later; a GPU is advised (a whole-body CT takes a few seconds on a recent GPU).

## Inputs

- NIfTI images of one patient, **co-registered** (same position; they may have different grids and fields of view).
  The **first image is the reference**: every output is written on its grid.
- One modality per image: `CT` (in HU), `PET` (in SUV), `MR` (any weighting).
- Preprocessing is done for you (`oncorep.preprocessing`): the other images are resampled onto the reference, the
  volume is cropped to the body and resampled to 1.5 x 1.5 x 2 mm on an axis-aligned grid, and intensities are
  normalised per modality (CT: HU / 1000 clipped to [-1, 3]; PET: log(1 + SUV); MR: clipped to its 0.5-99.5
  percentiles in the body, then z-scored). A sequence that does not cover part of the body is treated as absent where
  it is out of view.

## Detection

```bash
oncorep detect --images ct.nii.gz pet.nii.gz --modalities CT PET --weights detector --out results/ [--flip]
```

Writes, on the reference grid:

| File | Content |
| --- | --- |
| `probability.nii.gz` | lesion probability |
| `heat.nii.gz` | lesion-centre heatmap (probability) |
| `lesions.nii.gz` | connected components of probability >= 0.5 (`--threshold`), one label per lesion |
| `lesions.json` | each component's volume, peak probability and its position (RAS mm) |
| `candidates.csv` | ranked lesion candidates: score, position (RAS mm and reference voxel), heat and probability |

Candidates (`--mode`): `union` (default: heatmap maxima and segmented components together), `heat` or `seg`.
Several `--weights` are averaged; `--flip` adds the left-right mirrored pass.

## Interactive segmentation

From the command line, with a prompt file:

```bash
oncorep segment --images t1c.nii.gz flair.nii.gz --modalities MR MR --weights interactive-v2 \
                --prompts prompts.json --out lesion.nii.gz [--probability lesion_prob.nii.gz]
```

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

Coordinates are RAS millimetres (`"space": "world"`), voxel indices of the reference image (`"voxel"`), or (z, y, x)
indices of the network grid (`"grid"`). Initial prompts: `lassos` (`{"point": p, "axial": [...], "coronal": [...],
"sagittal": [...]}`, closed polygons on the three planes through the point), `clicks`, `negative_clicks`, `box` (two
opposite corners; the same z for a 2D box on one slice), `scribbles`, `negative_scribbles` (polylines). The network
predicts from the initial prompts, then once after each correction, the previous mask becoming a prompt.

In Python, a session encodes the images once and decodes once per interaction:

```python
import oncorep

volume = oncorep.load(["ct.nii.gz", "pet.nii.gz"], ["CT", "PET"])
net = oncorep.load_network("interactive-v2", "cuda")
session = oncorep.InteractiveSession(volume, net)

zyx = volume.world_to_voxel([12.5, -40.0, 88.0])
session.add_click(zyx)                       # or set_lassos, set_box, add_scribble
session.predict()
session.add_click(zyx + [0, 6, 0], positive=False)
session.predict()
volume.save(session.mask.astype("uint8"), "lesion.nii.gz", order=0, dtype="uint8")
```

Behaviour worth knowing:

- **Block.** The network sees one block around the prompts: their extent plus 20 mm on each side, the smallest of
  64 x 160 x 160, 96 x 192 x 192 or 128 x 256 x 256 voxels that holds it (larger extents: multiples of 32). The block
  is chosen from the prompts only, never from an image analysis. A click alone gives the smallest block, so a lesion
  reaching beyond the block (13 x 24 x 24 cm around the click) needs a box, lassos or a further prompt farther out. A prompt outside the block
  moves the block (the new one also holds the current mask).
- **Lassos (v1 and v2).** Within a tolerance of each lasso's contour (20 % of the cross-section's equivalent diameter,
  2-6 mm) the lasso is treated as imprecise and snapped onto the lesion's edge; beyond it, it is a deliberate choice
  and is kept on the drawn plane (`respect_lassos`, on by default). The planes are those of the network's axis-aligned
  grid through the point.
- **Previous mask.** After each prediction the mask becomes the "previous mask" prompt; `session.set_mask()` replaces
  it, for example with a mask the user edited.
- **v1 networks** read lassos, clicks, boxes and the previous mask, not scribbles.

## Weights

`--weights` (and `oncorep.load_network`) takes a released name (`detector`, `interactive-v1`, `interactive-v2`,
downloaded from the Hugging Face repository `HEMONCedric/IMPACT-OncoRep`, or `ONCOREP_HF_REPO`), a
`hf://<user>/<repo>/<file>` path, or a local file: a release file, a KonfAI checkpoint or a bare state dict. The
architecture is read from the weights. `oncorep export <checkpoint> <release.pt>` writes a release file.

## Method in short

- **Network** (`oncorep/model.py`): each present sequence goes alone through one shared 3D residual encoder (nnU-Net
  ResEnc layout, 6 stages, 16-160 channels, 9.3 M parameters); at every stage the sequences' features are pooled by
  mean and max and projected back, so the network accepts any number and order of sequences; one U-Net decoder outputs
  2 segmentation logits and 1 lesion-centre heatmap logit.
- **Detector**: trained from scratch for 2000 epochs of 1000 iterations (blocks of 64 x 160 x 160 voxels, batch 4) on
  segmentation (Dice + cross-entropy, per-lesion Dice, deep supervision), a CenterNet heatmap and a false-positive
  loss far from lesions, with mined hard negatives and positives; AdamW then SGD (see the configurations).
- **Interactive**: a prompt encoder adds the prompts' features to the image features of every stage through gates
  that start at 0, so fine-tuning starts from the detector's behaviour. Prompt channels: lasso, lasso validity,
  positive clicks, box, negative clicks, previous mask, positive scribbles, negative scribbles. v1 learns from
  simulated lassos at four levels of care, including deliberate 3D edits; v2 is trained on simulated sessions whose
  corrections are chosen from the network's own predictions during training (as in SAM and nnInteractive).

## Repository

```
oncorep/
  model.py           FusionUNet (plain PyTorch)
  preprocessing.py   NIfTI -> network grid and back
  detection.py       sliding-window inference, candidates, lesion components
  prompts.py         lassos, clicks, boxes, scribbles -> prompt channels; the lasso contract
  interactive.py     InteractiveSession
  weights.py         checkpoint loading, Hugging Face download, release export
  cli.py             oncorep detect | segment | export
configs/             KonfAI training configurations, exactly as run
tests/               python -m unittest discover tests
```
