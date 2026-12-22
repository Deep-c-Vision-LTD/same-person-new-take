# Same person, new take

Code, analysis plan and per-person results for:

> **Same Person, New Take: One-Shot Fine-Tuning of a Facial Expression Classifier Keeps About Half of Its Gain on Acted Video**
> Hamit Soyel. Manuscript prepared for *IEEE Signal Processing Letters*, December 2026.

## The result in one paragraph

One labeled image per expression can adapt a facial expression classifier to a new
person. If those images come from the recording that is tested, part of the gain belongs
to the recording. We score the same test images with labeled images from their own take and
from a new take, on photographs of 70 people (KDEF) and acted speech videos of 91 actors
(CREMA-D), with four frozen backbones. With a new take, **fine-tuning** keeps
**65%** of its gain on photographs and **52%** on video (from 13.7 to 7.1 points),
and **centering** on the mean of the labeled images, which does not use their labels, overtakes it on
video (9.3 points). Centering first and learning from the labels second, under a penalty
learned from other people, gains **5.3** and **10.1** points. This is level with fine-tuning on
photographs and 3.0 points more on video. On photographs the same penalty without centering does slightly
better (5.8). On video the labels add **6.4** points to centering within a take and
**0.7** across takes (gains on neutral and sad images, a loss on angry ones). Every interval is a bootstrap over people.

## Data

Neither dataset is redistributed here, and neither are features or images. `cremad_eyes.csv` holds
the eye positions that we found in the CREMA-D frames. It is derived from CREMA-D and shared, like
CREMA-D, under the Open Database License 1.0, https://opendatacommons.org/licenses/odbl/1-0/.

* **KDEF**: request access at https://www.kdef.se and unpack it. The scripts expect
  the folder that holds `AF01ANFL`-style file names, one subfolder per person and series. We use all
  70 people (AF01 to AF35, AM01 to AM35), both series, all seven expressions, and the views S, HL and HR.
* **CREMA-D**: `00_get_cremad.py` downloads the 7,442 videos (about 2.4 GB) from the
  official repository, https://github.com/CheyneyComputerScience/CREMA-D.

## Reproduce

Without either dataset, from the per-person results in `results/`:

```bash
# the results of the letter, with the outcome of predictions 1, 2 and 5 to 15
python tables.py results/final summary.json
# predictions 3 and 4 and the first versions of the others, from the registered scripts
python registered.py results/registered_sealed
```

From the images. Use a virtual environment, because the option `-I` ignores packages installed with
`pip install --user`. The output folders must exist. The commands overwrite the stored results, so copy
`results/` first.

```bash
pip install -r requirements.txt

# features; the first run of an encoder needs HF_HUB_OFFLINE=0 in front of the command to fetch its weights
python -I 01_extract.py ferv wide KDEF_ROOT features          # also dino, clip, siglip; crops wide and gray
python -I 03_cremad_frames.py crops CREMAD_VIDEOS cremad_eyes.csv CROPS
python -I 04_cremad_features.py ferv CROPS features/cremad_ferv.npz
python -I 04_cremad_features.py ferv CROPS features/ieo_ferv.npz IEO

# one dataset, one encoder, one division of the people into folds (seed 0, 1 or 2)
python run.py    cremad features/cremad_ferv.npz results/final/cremad_ferv_s0.json 0
python center.py cremad features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/final_center/cremad_ferv_s0.json 0
python extra.py  cremad features/cremad_ferv.npz results/final_extra/cremad_ferv_s0.json 0
python repeat.py cremad features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/repeat/cremad_ferv_s0.json 0
python parts_check.py cremad features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/final_center/cremad_ferv_s0.json results/parts/cremad_ferv_s0.json 0

# KDEF only
python settings_check.py kdef features/ferv_wide.npz results/final/kdef_ferv_s0.json results/settings/kdef_ferv_s0.json 0

# CREMA-D only
python budget.py         features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/budget/cremad_ferv_s0.json 0
python split_check.py    features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/split/cremad_ferv_s0.json 0
python unsorted.py       features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/unsorted/cremad_ferv_s0.json 0
python mix_check.py      features/cremad_ferv.npz results/final/cremad_ferv_s0.json results/mix/cremad_ferv_s0.json 0
python sentence_check.py features/cremad_ferv.npz features/ieo_ferv.npz results/final/cremad_ferv_s0.json results/final_center/cremad_ferv_s0.json results/sentence/cremad_ferv_s0.json 0
```

For `join.py`, `joined.py` and `finetune.py` see the usage line in each script. `joined.py` keeps an existing
first output file; delete it to compute it again. For DINOv2 put `LRS=1e-7,3e-7,1e-6,3e-6` in front of
`finetune.py`; the default values are those for FER-ViT.

Backbones: `ferv` is trpakov/vit-face-expression, `dino` facebook/dinov2-base, `clip`
openai/clip-vit-large-patch14, `siglip` google/siglip-large-patch16-256. `04_cremad_features.py` and
`finetune.py` run on Apple's GPU only, `01_extract.py` falls back to the CPU; for another GPU change `mps`
in these scripts. Features take about 1 to 4 minutes per backbone on KDEF and 2 to 10 on CREMA-D, `run.py`
5 (KDEF) to 45 (CREMA-D) processor minutes per file.

Used here: Python 3.9.6, numpy 2.0.2, scipy 1.13.1, scikit-learn 1.6.1, joblib 1.5.1, matplotlib 3.9.4,
torch 2.8.0, torchvision 0.23.0, transformers 4.48.2, opencv-python 4.10.0.84, Pillow 10.4.0,
sentencepiece 0.2.2, protobuf 6.33.0.

## Layout

| File | What it does |
|---|---|
| `PLAN_CREMAD.md` | analysis plan for CREMA-D with predictions, amendments, outcomes and the hashes of the scripts. Folders named `superseded/` there hold earlier versions and are not part of this release |
| `photos.py` | errors of the original KDEF release, corrected, and the fixed crops |
| `03_cremad_frames.py` | one aligned crop per video frame, and the list of clips that are left out, with reasons. Two more clips have no crops and drop out: 1076_MTI_NEU (only two frames can be read) and 1076_MTI_SAD (no face found) |
| `cremad_eyes.swift`, `cremad_eyes.csv` | finds the eyes in the video frames (macOS), and its output |
| `run.py` | main analysis: person-independent classifier, similarity fusion, centering, fine-tuning, learned penalty, label budgets, controls |
| `center.py` | centering followed by fine-tuning or by the learned penalty (our method) |
| `extra.py` | neutral subtraction, adapted LDA, new takes from the test angle |
| `repeat.py` | how much of a person's logits returns in another take |
| `budget.py` | gain over the number of takes with middle frames only |
| `split_check.py` | about 50 labels per actor: random frames, held-out clips, held-out sentences |
| `sentence_check.py` | a new take with the same sentence, at low and high intensity |
| `unsorted.py` | centering on clips drawn at random, whatever they show |
| `mix_check.py` | centering on six neutral clips for everybody, and on clips of a new actor that are mostly neutral |
| `settings_check.py` | our method with other numbers of directions and other shrinkage, and with both chosen on training people |
| `parts_check.py` | the main result by tested sentence and by expression, and fine-tuning with a new take when its penalty was tuned for the same take |
| `join.py`, `joined.py` | a stronger person-independent classifier: the features of the four backbones side by side |
| `finetune.py` | fine-tuning of the whole network for every person, instead of the classifier only |
| `common.py`, `adapt.py` | shared pieces |
| `02_kdef.py`, `12_centred.py` | first analyses, run on KDEF before any CREMA-D result was opened; the settings were fixed there. Replaced by `run.py` and `center.py` |
| `05_cremad.py`, `08_adapt.py`, `11_split.py` | the registered scripts, replaced by `run.py` before their output was opened; `registered.py` judges their predictions. Run once on each version of the data, for DINOv2 twice on the first one, because its features had been computed in half precision. The files in `results/registered_sealed` are from the corrected data |
| `tables.py`, `figure.py` | numbers and figure of the letter |
| `results/` | accuracy of every person in percent, in the order of the sorted person codes (KDEF F01 to M35, CREMA-D 1001 to 1091; `results/sentence`: the 84 actors with every clip of sentence IEO). `results/repeat` holds sums for correlations instead. `results/parts` also holds tables by expression and by tested sentence (columns DFA, IOM, ITH, ITS, IWL, IWW, MTI, TAI, TIE, TSI, WSI; KDEF: series A, B; `null`: incomplete series). `results/finetune` (two backbones) and `results/registered_sealed`: first split only |
| `FEATURES.sha256` | checksums of the feature files behind the results (equal only on the same hardware and library versions; `all_wide` and `cremad_all`: `join.py` with ferv, dino, clip, siglip in this order) |

## Things to know

* **"Registered" means listed with its hash in `PLAN_CREMAD.md` before the video results were opened.** The
  plan is our own file with our own dates, not a public registration. The code and the checks were made
  with AI agents. "Reviewer", "auditor" and "independent check" in the plan mean such checks, not journal
  review.
* **Our method was not planned.** The plan contained the learned penalty without centering. On video it
  did not beat centering for any backbone. We saw this in the first of three splits and then combined
  the two (amendment 5), so the gains of our method are exploratory. The DINOv2 results seen at
  that moment were wrong; with the right ones the planned penalty fails as well. The comparison of the same
  and a new take was planned.
* **We cannot show that the learned penalty removes take effects.** Without centering, the same penalty
  with S_w estimated inside single takes only (`comp_within`) does as well with a new take (full minus this: +0.2 [-0.1, 0.4] points on photographs,
  -0.2 [-0.3, -0.1] on video).
* **On video, our method beats centering on some expressions only.** With a new take it is ahead on neutral
  (+5.1 [3.8, 6.4]), sad (+4.2 [2.8, 5.6]) and fearful images (+1.2 [0.1, 2.3]), and behind on angry (-4.4 [-5.3, -3.5]) and
  disgusted ones (-1.4 [-2.1, -0.7]). Over the five emotions this averages -0.2 [-0.5, 0.2]. On photographs it is ahead on every expression, but clearly only on neutral.
  `parts_check.py` was added after all results had been seen.
* **How much fine-tuning keeps differs between sentences**: 36 to 72% over the eleven tested ones. When sentences
  are resampled as well as people, the interval is [46, 59]% instead of [48, 56]%. When its penalty is
  tuned for the same take but used with a new one, it keeps only 41% on video and 60% on photographs.
* **The two fixed settings of the learned penalty were chosen on KDEF**, which is also a test dataset (30 directions,
  10% shrinkage). Chosen on training people instead, they give 5.4 [4.3, 6.5] points there with a new take, against 5.3. Over all
  settings tried, the gain lies between 4.7 and 5.5 (`settings_check.py`, also added after all results had been seen).
* **Centering needs no labels, but a similar mix of expressions for every person.** One image of every expression
  is a set that somebody had to pick. On CREMA-D, where all expressions are equally frequent in the clips used here, the mean of six clips drawn at
  random from the actor's other sentences gains 7.9 points [7.0, 8.8], more than fine-tuning with one label per
  expression (7.1), and sixteen clips gain 10.6 [9.7, 11.6]. The clips need not show several expressions: six neutral
  clips, for the training people and the new actor alike, gain 8.6 [7.8, 9.6]. What hurts is a difference between people.
  If the training people keep their balanced clips and 50, 70 or 90% of the new actor's clips are neutral, the gain falls
  to 6.9, 5.0 and 2.6, the first level with fine-tuning, the others below. Six clips that all show one expression, drawn anew for every set,
  gain only 1.9, and a single clip costs accuracy (-2.1). These tests (`unsorted.py`, `mix_check.py`) were added
  after all results had been seen.
* **The additive model (equation (1) of the letter) may explain why centering keeps more, not how much each method loses.** Person by person it
  fits only in part. On photographs, people whose own way of an expression (the residual in the letter) loses more covariance from one take to
  another lose more with fine-tuning (partial rank correlation 0.36 [0.12, 0.56], given what their mean loses), but
  the loss of centering does not clearly follow what the mean loses (0.15 [-0.10, 0.38]). On video both losses follow
  that of the mean (centering 0.40 [0.18, 0.57], fine-tuning 0.33 [0.12, 0.51]). There, what the own way
  of an expression loses does not explain the loss of fine-tuning (0.07 [-0.12, 0.27]), and people whose own way
  loses more even lose less with centering (-0.29 [-0.47, -0.08]). If the share that every person loses is taken
  instead of the amount, no relation is clear (fine-tuning: 0.23 [-0.04, 0.48] with the own way on photographs,
  0.14 [-0.05, 0.33] with the mean on video). The mean returns more partly because it averages over the takes of
  all expressions. `tables.py` computes these numbers; the test was added after all results had been seen.
* **Every video frame is cropped on its own.** The first version of this study cut the three frames
  of a clip with one box. The labeled image from the tested clip then had the framing of the test image,
  and no other labeled image had it. With that version, fine-tuning gained 16.3 points
  on video with the same take and 7.1 with a new take, and our method 21.1 and 9.9;
  with aligned frames the numbers are 13.7 and 7.1, and 18.6 and 10.1. A code audit had pointed
  to this before the video results were opened, but a small test on photographs showed no effect and
  we judged it minor. A later check on the videos showed the effect, and all analyses were run again
  (`PLAN_CREMAD.md`, amendment 8).
* **DINOv2 needs single precision on Apple's GPU.** In half precision it returned wrong
  features. `04_cremad_features.py` therefore uses single precision. The error was found after
  the first results had been seen. On video, fine-tuning kept 36% of its gain with the wrong features, 44%
  after this correction, and 52% after the correction of the crops. Both errors had made the loss look larger.
* **Errors in the original releases.** KDEF: in series A of man 21 the names for afraid and sad are
  exchanged (`AM21AF*` shows sadness, `AM21SA*` fear), `AM31H.JPG` is `AM31SUHR` and `AF31V.JPG` is
  `AF31SAHL`, ten photographs are blank, and two scans are not cropped. `photos.py` corrects what can
  be corrected. The first version of this study used the wrong names; with the right ones fine-tuning keeps
  65% of its gain on KDEF instead of 62%. CREMA-D: several recordings exist under two names, some of them
  with two different emotions, and a few clips are damaged. `03_cremad_frames.py` lists the clips that are
  left out.
* **Intervals are not corrected for the number of comparisons.** For the mean of the four backbones the main
  results hold after such a correction: the loss of fine-tuning with a new take on both datasets, and on video
  the lead of centering over fine-tuning and of our method over both.
* With the learned penalty, the smallest allowed penalty (1e-4) is chosen in most folds for same-take
  labeled images on KDEF. In a check on the first version of the data, with a grid down to
  1e-7, the mean gain with the same take rose by about 0.3 points and the one with a new take
  by 0.1.
* Sets with more than one image per expression are tuned with seven penalties on two of the
  five inner folds.
* Eleven actors have fewer than ten other complete sentences (8 or 9). For them "ten takes" means
  all of their other takes. `sentence_check.py` uses the 84 actors who have every clip of the
  sentence with several intensities. Its takes with the same words differ from the tested one in intensity;
  CREMA-D has no second take with the same words and the same intensity.
* Prediction 9 (random frames against whole clips) holds, but about half of the difference is
  a counting effect: holding out clips removes labeled images of the tested expression only. The letter
  compares random frames with held-out sentences, which does not have this problem.
* CREMA-D was exported with two color settings. 61 of the 91 actors have clips in both, mostly
  sentence TIE in one and the other sentences in the other, so that about 12% of the pairs of test
  image and labeled image from a new take mix the two. In a check on 30 actors this explained about 0.4 of
  the 8.5 points that fine-tuning lost with a new take; leaving out sentence TIE for all actors
  changed the loss by 0.0 points [-0.2, 0.2] (both with the first version of the data).
* `finetune.py`: the learning rates were set after a try on a few people whose accuracies were
  seen (FER-ViT), and moved down for DINOv2 after a first run on KDEF had lost accuracy. With a new take on
  video, the lowest rate and the largest number of steps were chosen in 19 of 20 folds, so whole-network
  fine-tuning may be worth a little more than we measured.
* The scripts of the additional checks named here (penalties down to 1e-7, color settings, sentence TIE) are
  not part of this release.
* Differences below about 0.2 points for a single backbone are within the solver's tolerance.

## Names in the code

File names, keys and comments keep the terms from before the letter was written:

| Letter | Code |
|---|---|
| new take | `separate`, separate take |
| labeled image | example |
| backbone | encoder |
| person-independent classifier | `population` |
| split | division, `seed` |
| penalty | prior |
| retention | `share` |
| similarity fusion | `raw` |
| centering | `centre` in `run.py`, `center` in `center.py` |
| fine-tuning | `head` |
| our method | `center_comp` |
| without centering | `comp` |
| isotropic penalty after centering | `center_head` |

Equation (1) in the comments of `center.py` is equation (2) of the letter.

## License

* **Code** (all `.py` files, `cremad_eyes.swift`, `requirements.txt`): MIT License, see `LICENSE`.
* **Plan, results and this text** (`PLAN_CREMAD.md`, `results/`, `summary.json`, `FEATURES.sha256`, `README.md`):
  Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.
* **`cremad_eyes.csv`**: Open Database License 1.0, because it is derived from CREMA-D,
  https://opendatacommons.org/licenses/odbl/1-0/.

KDEF and CREMA-D are not part of this repository and keep their own terms.

## Citation

```bibtex
@unpublished{soyel2026same,
  title  = {Same Person, New Take: One-Shot Fine-Tuning of a Facial Expression Classifier Keeps About Half of Its Gain on Acted Video},
  author = {Soyel, Hamit},
  note   = {Manuscript prepared for IEEE Signal Processing Letters},
  year   = {2026}
}
```
