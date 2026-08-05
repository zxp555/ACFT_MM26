#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM


class LlavaConfig(LlamaConfig):
    model_type = "llava_llama"
    ita_weight: float = 1.0
    itc_temp_init: float = 0.07
    add_eos: bool = True


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super().__init__(config)


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config: LlavaConfig):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # contrastive projectors and temperature
        self.vision_projector = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.text_projector   = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.itc_temp         = nn.Parameter(torch.tensor(config.itc_temp_init))
        self.ita_weight       = config.ita_weight

        self.post_init()

    def get_model(self):
        return self.model

    @torch.no_grad()
    def return_last_token_hidden(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        use_eos: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, CausalLMOutputWithPast]:
        # Mirror transformer forward to extract hidden states
        output_attentions    = output_attentions    if output_attentions    is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict          = return_dict          if return_dict          is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]  # (batch_size, seq_len, hidden_size)
        batch_size = (
            input_ids.shape[0]
            if input_ids is not None
            else inputs_embeds.shape[0]
        )

        # Determine index of global token
        if input_ids is not None:
            if use_eos:
                seq_lens = torch.where(input_ids == self.tokenizer.eos_token_id)[1].to(hidden_states.device)
            else:
                seq_lens = (torch.ne(input_ids, self.tokenizer.pad_token_id).sum(-1) - 1).to(hidden_states.device)
        else:
            seq_lens = hidden_states.new_full((batch_size,), hidden_states.size(1) - 1, dtype=torch.long)

        global_rep = hidden_states[
            torch.arange(batch_size, device=hidden_states.device),
            seq_lens,
            :
        ]
        return global_rep, outputs

    def forward(
        self,
        input_ids: Optional[torch.LongTensor]            = None,
        attention_mask: Optional[torch.Tensor]           = None,
        position_ids: Optional[torch.LongTensor]         = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor]       = None,
        labels: Optional[torch.LongTensor]               = None,
        use_cache: Optional[bool]                        = None,
        output_attentions: Optional[bool]                = None,
        output_hidden_states: Optional[bool]             = None,
        images: Optional[torch.FloatTensor]              = None,
        negative_images: Optional[torch.FloatTensor]     = None,
        captions: Optional[torch.LongTensor]             = None,
        image_sizes: Optional[List[List[int]]]           = None,
        return_dict: Optional[bool]                      = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        import json
        model_details = [] 

        input_ids, attention_mask, past_key_values, \
        inputs_embeds, labels, image_features_pos = self.prepare_inputs_labels_for_multimodal(
            input_ids,
            attention_mask,
            past_key_values,
            labels,
            images,
        )
        
        # outputs = super().forward(
        #     input_ids=input_ids,
        #     attention_mask=attention_mask,
        #     position_ids=position_ids,
        #     past_key_values=past_key_values,
        #     inputs_embeds=inputs_embeds,
        #     labels=labels,
        #     use_cache=use_cache,
        #     output_attentions=output_attentions,
        #     output_hidden_states=output_hidden_states,
        #     return_dict=return_dict,
        # )
        # logits   = outputs.logits   if return_dict else outputs[1]
        # gen_loss = outputs.loss     if return_dict else None
        
        outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        gen_loss = None
        
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            gen_loss = loss_fct(shift_logits, shift_labels)
                    
        if negative_images is None:
            raise ValueError("`negative_images` must be provided for contrastive loss.")
        if isinstance(negative_images, list) or negative_images.ndim == 5:
            concat_neg = torch.cat(negative_images, dim=0)
            neg_feats  = self.encode_images(concat_neg)
            sizes      = [img.shape[0] for img in negative_images]
            neg_feats  = torch.split(neg_feats, sizes, dim=0)
            image_features_neg = [x.flatten(0,1) for x in neg_feats]
        else:
            image_features_neg = self.encode_images(negative_images)


        img_pos_hidden, _ = self.return_last_token_hidden(
            input_ids   = None,
            inputs_embeds= image_features_pos,
            use_eos     = self.config.add_eos,
        )
        img_pos_emb = F.normalize(self.vision_projector(img_pos_hidden), dim=-1)

        img_neg_hidden, _ = self.return_last_token_hidden(
            input_ids    = None,
            inputs_embeds = image_features_neg,
            use_eos      = self.config.add_eos,
        )
        img_neg_emb = F.normalize(self.vision_projector(img_neg_hidden), dim=-1)

        if captions is None:
            raise ValueError("`captions` must be provided for contrastive loss.")
        txt_hidden,_ = self.return_last_token_hidden(
            input_ids    = captions,
            inputs_embeds= None,
            use_eos      = False,
        )
        txt_emb = F.normalize(self.text_projector(txt_hidden), dim=-1)

        sim_pos = (txt_emb * img_pos_emb).sum(-1) / self.itc_temp
        sim_neg = (txt_emb * img_neg_emb).sum(-1) / self.itc_temp
        import os
        sim_pos_list = sim_pos.detach().cpu().tolist()
        sim_neg_list = sim_neg.detach().cpu().tolist()
        log_obj = {"sim_pos": sim_pos_list, "sim_neg": sim_neg_list}
        log_path = os.environ.get(
            "ACFT_SIM_LOG",
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "..", "EmbeddingDistance", "sim_stats.jsonl"),
        )
        log_path = os.path.abspath(log_path)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(log_obj, ensure_ascii=False) + "\n")
        cl_loss = -torch.log(
            torch.exp(sim_pos) / (torch.exp(sim_pos) + torch.exp(sim_neg))
        ).mean()
        print(f"cl_loss: {cl_loss}, gen_loss: {gen_loss}")
        total_loss = cl_loss if gen_loss is None else gen_loss + self.ita_weight * cl_loss

        if return_dict:
            return CausalLMOutputWithPast(
                loss            = total_loss,
                logits          = logits,
                past_key_values = outputs.past_key_values,
                hidden_states   = outputs.hidden_states,
                attentions      = outputs.attentions,
            )
        else:
            return (total_loss, logits) + outputs[2:]


    def add_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        **kwargs
    ):
        images     = kwargs.pop("images", None)
        image_sizes= kwargs.pop("image_sizes", None)
        inputs     = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs["images"]      = images
        if image_sizes is not None:
            inputs["image_sizes"]= image_sizes
        return inputs


AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
