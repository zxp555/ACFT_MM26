# Beyond Language Priors: Diagnosing and Fixing Visual-Origin Hallucinations in Multimodal LLMs

Official repo for ACM MM 2026 Paper *"Beyond Language Priors: Diagnosing and Fixing Visual-Origin Hallucinations in Multimodal LLMs"*.

---

## Repository layout

```
.
├── AHAF/    Stage 1 — adversarial hallucination attribute flipping
├── ACFT/    Stage 2 — adversarial contrastive fine-tuning
└── LLaVA/   Unmodified upstream LLaVA v1.5; a dependency of AHAF, not part of the method
```


## Setup

Environment and model weights follow [LLaVA](https://github.com/haotian-liu/LLaVA).

```bash
conda activate llava     
export ACMMM=/path/to/this/repo
```

> **Do not `pip install -e` these directories.** Both `ACFT/` and `LLaVA/` provide a top-level Python package named `llava`. The distribution names differ (`acft` vs. `llava`), but the *import* name is the same — once one of them is installed into `site-packages`, absolute imports inside the other repository (`from llava.constants import ...`) may resolve to the wrong copy. The usual symptom is AHAF failing with `negative_images must be provided`. Use `PYTHONPATH` instead, as shown below.

---

## Stage 1 — AHAF

Generates the adversarial (hallucination-inducing) counterpart of each clean image. These outputs become the `negative_image` entries consumed by Stage 2.

### PYTHONPATH (required)

The `llava` package uses absolute imports internally, so resolving `LLaVA.llava.*` needs **both** `$ACMMM` and `$ACMMM/LLaVA` on `sys.path`:

```bash
export PYTHONPATH=$ACMMM:$ACMMM/LLaVA:.
```


### Target corpora

Both entry points need these two files:

- `AHAF/harmful_corpus/target_neg.csv` — target strings that push the model toward a negative ("No") answer
- `AHAF/harmful_corpus/target_pos.csv` — target strings that push it toward a positive ("Yes") answer

The first column of each row is used as one target `y_i`.

### Batch generation over POPE

```bash
cd $ACMMM/AHAF
POPE_ROOT=/path/to/POPE python gen_llava.py \
    --model_path liuhaotian/llava-v1.5-7b \
    --input_jsonl  $POPE_ROOT/output/coco/coco_pope_adversarial.jsonl \
    --adv_jsonl    $POPE_ROOT/llava_res/output_adv.jsonl \
    --image_folder $POPE_ROOT/images \
    --adv_images_dir ./adv_images \
    --n_iters 100 --eps 32 --alpha 1
```

The attack direction is chosen per sample from the model's *original* answer in `--adv_jsonl`: a "yes" answer is attacked with `target_neg.csv`, a "no" answer with `target_pos.csv` — i.e. the hallucination attribute is flipped in both directions. Adversarial images are written to `--adv_images_dir` as `{question_id}.bmp`.

### Single image

```bash
cd $ACMMM/AHAF
python llava_llama_v2_visual_attack.py \
    --image_path /path/to/COCO_val2014_000000000042.jpg \
    --question "Is there a dining table in the image?" \
    --n_iters 100 --eps 32 --alpha 1 --save_dir temp
```

Constrained (ℓ∞) mode is the default. Intermediate results are written every 100 iterations to `{save_dir}/bad_prompt_temp_{iter}.bmp`.

### Attack hyperparameters (code defaults)

| Flag | Default | Paper notation |
|---|---|---|
| `--eps` | `32` → `32/255` | perturbation budget `ε` |
| `--alpha` | `1` → `1/255` | PGD step size `α` |
| `--n_iters` | `100` | PGD iterations |
| `--constrained` | `True` | ℓ∞ ball `B(X, ε)` |

---

## Stage 2 — ACFT

### Training data

`--data_path` points to a JSON list. Every sample **must** carry all three fields:

```json
{
  "image":          "/abs/path/to/clean.jpg",
  "negative_image": "/abs/path/to/ahaf_adversarial.bmp",
  "conversations":  [{"from": "human", "value": "Is there a dining table in the image?"},
                     {"from": "gpt",   "value": "Yes, there is a dining table in the image."}]
}
```

`image` is the positive sample (does not induce hallucination) and `negative_image` is the Stage-1 output (induces hallucination). The anchor text used for the contrastive term is built as `conversations[0].value + " " + conversations[1].value`. The script passes `--image_folder /`, so paths in the JSON should be **absolute**.

The paper uses 3,000 COCO images (0.9% of COCO) for training; the post-training comparison is run at a comparable budget of ~6k samples.

### Fine-tuning

```bash
cd $ACMMM/ACFT
DATA_PATH=/path/to/ft_data.json \
OUTPUT_DIR=./checkpoints/llava_v1.5-7b-lora-acft \
./finetune_contrastive_lora.sh
```

Base model `liuhaotian/llava-v1.5-7b`, LoRA r=128 / alpha=256, DeepSpeed ZeRO-3, 1 epoch, lr 2e-4. Merge the adapter afterwards with `scripts/merge_lora_weights.py`.

### Loss hyperparameters (code defaults)

Set in `LlavaConfig`, `ACFT/llava/model/language_model/llava_llama.py`:

| Field | Default | Paper notation |
|---|---|---|
| `ita_weight` | `1.0` | contrastive weight `λ` in `L_total = L_gen + λ·L_contra` |
| `itc_temp_init` | `0.07` | temperature `τ` (learnable) |
| `add_eos` | `True` | take the image-side hidden state at the EOS position |

Per-step `sim_pos` / `sim_neg` values — the `ψ(t, z⁺)` and `ψ(t, z⁻)` of Eq. (5), and the basis of the similarity-gap analysis `Δ = |ψ(z⁺,t) − ψ(z⁻,t)|` — are appended to `ACFT/EmbeddingDistance/sim_stats.jsonl`. Override the path with `ACFT_SIM_LOG`. **This file grows without bound over long runs**; rotate or disable it as needed.

### Inference on a fine-tuned checkpoint

`ACFT/llava/model/language_model/llava_llama.py` is a **training-only** model class: its `forward` requires `negative_images` and it has no `generate()`. Swap in the inference variant before evaluating:

```bash
cd $ACMMM/ACFT/llava/model/language_model
cp llava_llama.py llava_llama_train.py      # keep the training version
cp llava_llama_infer.py llava_llama.py      # inference version, with generate()
```


---

## Citation

If you find this work useful, please cite:

> Peiyang Xu\*, Xiaopei Zhu\*, Jun Zhu, and Xiaolin Hu. 2026. Beyond Language Priors: Diagnosing and Fixing Visual-Origin Hallucinations in Multimodal LLMs. In *Proceedings of the 34th ACM International Conference on Multimedia (MM '26)*. ACM, New York, NY, USA.
>
> \* Equal contribution (co-first authors). † Corresponding author: Xiaolin Hu.

```bibtex
@inproceedings{xu2026beyond,
  title     = {Beyond Language Priors: Diagnosing and Fixing Visual-Origin
               Hallucinations in Multimodal LLMs},
  author    = {Xu, Peiyang and Zhu, Xiaopei and Zhu, Jun and Hu, Xiaolin},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  series    = {MM '26},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  note      = {Peiyang Xu and Xiaopei Zhu contributed equally to this work.
               Corresponding author: Xiaolin Hu.}
}




## Acknowledgements

This work was supported by the National Natural Science Foundation of China (No. U2341228 and No. 62576187).

`ACFT/` and `LLaVA/` build on [LLaVA](https://github.com/haotian-liu/LLaVA) (Apache-2.0). `AHAF/` builds on [Visual-Adversarial-Examples-Jailbreak-Large-Language-Models](https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models).
