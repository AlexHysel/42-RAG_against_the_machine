from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from .models import UnansweredQuestion, AnsweredQuestion, MinimalSource


class LLM:
    def __init__(self, model_path: str):
        self._tokenzier = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModelForCausalLM.from_pretrained(model_path,
                                                           dtype="auto",
                                                           device_map="auto")

    def answer(self,
               question: UnansweredQuestion,
               sources: list[MinimalSource]
              ) -> AnsweredQuestion:
        msg = [
            {"role": "user", "content": question.question},
        ]
        text = self._tokenizer.apply_chat_template(msg,
                                                   tokenize=False,
                                                   add_generation_prompt=True)
        model_inputs = self._tokenizer(
            [text], return_tensors="pt"
            ).to(self._model.device)

        with torch.inference_mode():
            generated_ids = self._model.generate(**model_inputs,
                                                 max_new_tokens=512)

        new_tokens = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids,
                                             generated_ids)
        ]

        answer = self._tokenizer.batch_decode(new_tokens,
                                                skip_special_tokens=True)[0]

        return AnsweredQuestion(question_id = question.question_id,
                                question = question.question,
                                sources = sources,
                                answer = answer)