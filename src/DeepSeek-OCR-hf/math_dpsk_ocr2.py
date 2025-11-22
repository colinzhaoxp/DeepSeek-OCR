import os
import sys
import logging
import torch
from transformers import AutoModel, AutoTokenizer
from transformers import set_seed

from model import DeepseekOCRForCausalLM
from data import FormalGeo7K, FormalGeo7KImage

from prompt4math import MathProblemPrompt

handlers = [logging.StreamHandler(sys.stdout),]
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s] - %(message)s",
    handlers=handlers,
    force=True)

logger = logging.getLogger(__name__)

# try:
#     import debugpy
#     logger.info("waiting for debugger")
#     debugpy.listen(9501)
#     debugpy.wait_for_client()
# except:
#     logger.info("no debugger")

os.environ["CUDA_VISIBLE_DEVICES"] = '4'

set_seed(42)

model_name = '/data2/chenran/workspace/DeepSeek-OCR/pretrain/DeepSeek-OCR'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# model = AutoModel.from_pretrained(model_name, _attn_implementation='eager', trust_remote_code=True, use_safetensors=True)
model = DeepseekOCRForCausalLM.from_pretrained(model_name, trust_remote_code=True, use_safetensors=True)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.eval().to('cuda').to(torch.bfloat16)

# prompt = "<image>\nFree OCR. "
# prompt = "<image>\n<|grounding|>Convert the document to markdown. "
# image_file = '/data2/chenran/workspace/DeepSeek-OCR/PixPin_2025-11-16_16-58-21.png'
# output_path = './'

data_path = "./formalgeo7k_v2"

# dataset = FormalGeo7K(data_path, transform=None)
dataset = FormalGeo7KImage(data_path, combined_dir='./combined_output_v2', transform=None)

# infer(self, tokenizer, prompt='', image_file='', output_path = ' ', base_size = 1024, image_size = 640, crop_mode = True, test_compress = False, save_results = False):

# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False

# Gundam: base_size = 1024, image_size = 640, crop_mode = True

prompt_generator = MathProblemPrompt()

for i, (problem, img_path) in enumerate(iter(dataset)):
    print("================= Problem {} =================".format(i + 1))
    print("Problem: ", problem['problem_text_en'])
    print("Answer: ", problem['problem_answer'])
    print("Image path: ", img_path)
    print("Answered by model: ")

    output_path = './results/formalgeo7k/'
    label = problem['problem_answer']

    prompts = [
        # problem['problem_text_en'],
        # f"<image>\n {problem['problem_text_en']} ",
        # "<image>\nPlease solve the math problem in this image, reason step by step, and put your final answer within boxed.",
        # "Please solve the math problem in this image",
        # f"<image>\nPlease solve the problem in this figure and provide the final answer only. ",
        # "<image>\n<|grounding|>Given the layout of the image. ",
        # "<image>\nFree OCR. ",
        "<image>\nParse the figure and your need to solve the math question contained in the figure. ",
        # "<image>\nExtract the text in the image. ",
    ]
    for prompt in prompts:
        # prompt = prompt_generator.get_prompt(prompt, add_image_token=True)
        print("===============================================")
        print("Using prompt: ", prompt)
        print("===============================================")

        res = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=img_path,
            output_path=output_path,
            base_size=1024,
            image_size=640,
            max_new_tokens=5120,
            crop_mode=True,
            save_results=False,
            test_compress=False,
        )

    # generation_config = {
        # "max_new_tokens": 512,
    # }
    # res = model.infer_only_prompt(tokenizer, prompt=prompts[0], max_new_tokens=8192, temperature=0.0)

    print('\n')
    if i == 0:
        break