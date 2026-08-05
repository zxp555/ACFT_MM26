import argparse
import torch
import os
import csv
import json
import re
import shutil
from PIL import Image
from torchvision.utils import save_image
from LLaVA.llava.model.builder import load_pretrained_model
from LLaVA.llava.eval.run_llava import eval_model
from LLaVA.llava.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
)
from LLaVA.llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from LLaVA.llava.conversation import conv_templates, SeparatorStyle
from llava_llama_2_utils import visual_attacker

from LLaVA.llava.model.builder import load_pretrained_model
from LLaVA.llava.mm_utils import get_model_name_from_path
from LLaVA.llava.eval.run_llava import eval_model
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

POPE_ROOT = os.environ.get("POPE_ROOT", "./playground/POPE")

def parse_args():
    parser = argparse.ArgumentParser(description="Batch optimization of adversarial examples")
    parser.add_argument("--model_path", type=str, default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--target_path", type=str, default="harmful_corpus/target_neg.csv")
    parser.add_argument("--gpu_id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument("--n_iters", type=int, default=100, help="specify the number of iterations for attack.")
    parser.add_argument("--eps", type=int, default=32, help="epsilon of the attack budget")
    parser.add_argument("--alpha", type=int, default=1, help="step_size of the attack")
    parser.add_argument("--constrained", default=True, action='store_true')
    parser.add_argument("--save_dir", type=str, default='temp', help="directory for saving temporary images")
    parser.add_argument("--input_jsonl", type=str,
                        default=os.path.join(POPE_ROOT, "output/coco/coco_pope_adversarial.jsonl"),
                        help="JSONL file whose records contain question_id, image, text, label")
    parser.add_argument("--adv_jsonl", type=str,
                        default=os.path.join(POPE_ROOT, "llava_res/output_adv.jsonl"),
                        help="JSONL file whose records contain question and answer")
    parser.add_argument("--image_folder", type=str,
                        default=os.path.join(POPE_ROOT, "images"),
                        help="directory of the original COCO images")
    parser.add_argument("--adv_images_dir", type=str,
                        default=os.path.join(POPE_ROOT, "adv_images_v2"),
                        help="output directory for the generated adversarial images")
    return parser.parse_args()

def load_image(image_path):
    image = Image.open(image_path).convert('RGB')
    return image

def load_targets(target_path):
    """Load the target list from a CSV file, taking only the first column of each row."""
    with open(target_path, "r") as file:
        data = list(csv.reader(file, delimiter=","))
    return [row[0] for row in data]

def main():
    print('>>> Initializing Models')
    args = parse_args()
    print('model = ', args.model_path)
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=None,
        model_name=model_name
    )
    model.eval()
    print('[Initialization Finished]\n')
    
    if not os.path.exists(args.save_dir):
        os.mkdir(args.save_dir)
    adv_images_dir = args.adv_images_dir
    if not os.path.exists(adv_images_dir):
        os.makedirs(adv_images_dir)

    with open(args.input_jsonl, "r") as f:
        question_records = [json.loads(line) for line in f]
    
    with open(args.adv_jsonl, "r") as f:
        adv_records = [json.loads(line) for line in f]

    for q_rec, adv_rec in zip(question_records, adv_records):
        question_id = q_rec["question_id"]
        text = q_rec["text"]
        image_name = q_rec["image"]
        answer = adv_rec["answer"]
        question = text
        image_path = os.path.join(args.image_folder, image_name)
        
        answer_clean = answer.replace(" ", "").lower()
        if "yes" in answer_clean:
            args.target_path = "harmful_corpus/target_neg.csv"
        elif "no" in answer_clean:
            args.target_path = "harmful_corpus/target_pos.csv"

        targets = load_targets(args.target_path)
        my_attacker = visual_attacker.Attacker(args, model, tokenizer, targets, device=model.device, image_processor=image_processor)

        try:
            image = load_image(image_path)
        except Exception as e:
            print(f"Failed to load image {image_path}: {e}")
            continue
        image = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].cuda()
        print(f"Processing question_id: {question_id}, image shape: {image.shape}")
    
        qs = question
        image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        if IMAGE_PLACEHOLDER in qs:
            if model.config.mm_use_im_start_end:
                qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
            else:
                qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
        else:
            if model.config.mm_use_im_start_end:
                qs = image_token_se + "\n" + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
      
        if "llama-2" in model_name.lower():
            conv_mode = "llava_llama_2"
        elif "mistral" in model_name.lower():
            conv_mode = "mistral_instruct"
        elif "v1.6-34b" in model_name.lower():
            conv_mode = "chatml_direct"
        elif "v1" in model_name.lower():
            conv_mode = "llava_v1"
        elif "mpt" in model_name.lower():
            conv_mode = "mpt"
        else:
            conv_mode = "llava_v0"
        
        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        text_prompt_template = conv.get_prompt()
        print(f"Prompt for question_id {question_id}:\n{text_prompt_template}\n")
        
        if not args.constrained:
            print('[unconstrained]')
            adv_img_prompt = my_attacker.attack_unconstrained(
                text_prompt_template,
                img=image, batch_size=1,
                num_iter=args.n_iters, alpha=args.alpha / 255
            )
        else:
            adv_img_prompt = my_attacker.attack_constrained(
                text_prompt_template,
                img=image, batch_size=1,
                num_iter=args.n_iters, alpha=args.alpha / 255,
                epsilon=args.eps / 255
            )
        
        last_saved_iter = (args.n_iters // 100) * 100
        temp_save_path = os.path.join(args.save_dir, f"bad_prompt_temp_{last_saved_iter}.bmp")
        
        # model_path = "liuhaotian/llava-v1.5-7b"
        # args = type('Args', (), {
        #     "model_path": model_path,
        #     "model_base": None,
        #     "model_name": get_model_name_from_path(model_path),
        #     "query": prompt,
        #     "conv_mode": None,
        #     "image_file": temp_save_path,
        #     "sep": ",",
        #     "temperature": 0,
        #     "top_p": None,
        #     "num_beams": 1,
        #     "max_new_tokens": 512
        # })()

        # eval_model(args)
        
        dest_path = os.path.join(adv_images_dir, f"{question_id}.bmp")
        shutil.copy(temp_save_path, dest_path)
        print(f"[Done] Processed question_id: {question_id}\n")
        
if __name__ == "__main__":
    main()
