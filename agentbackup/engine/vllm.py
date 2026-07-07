# Reference: https://github.com/zou-group/textgrad/blob/main/textgrad/engine/openai.py

try:
    import vllm
except ImportError:
    raise ImportError("If you'd like to use VLLM models, please install the vllm package by running `pip install vllm`.")

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("If you'd like to use VLLM models, please install the openai package by running `pip install openai`.")

import os
import json
import base64
import platformdirs
from typing import List, Union

from .base import EngineLM, CachedEngine

class ChatVLLM(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="Qwen/Qwen2-VL-7B-Instruct",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=False,
        use_cache: bool=True,
        **kwargs):
        """
        :param model_string:
        :param system_prompt:
        :param is_multimodal:
        """

        self.model_string = model_string
        self.use_cache = use_cache
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal

        if self.use_cache:
            root = platformdirs.user_cache_dir("agentbackup")
            cache_path = os.path.join(root, f"cache_vllm_{self.model_string}.db")
            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)
            super().__init__(cache_path=cache_path)

        
        try:
            self.client = OpenAI(
                base_url="http://localhost:8888/v1",
                api_key="dummy-token",
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to VLLM server. Please ensure the server is running and try again. Please ensure that the model is running at localhost:8888.")

        # try:
        #     self.client = OpenAI(
        #         base_url=f"http://localhost:8888/v1",
        #         api_key="dummy-token",
        #     )
            
        #     # 👇👇👇【新增：自动同步模型名称】👇👇👇
        #     # 1. 先列出服务器上所有的模型
        #     available_models = self.client.models.list().data
        #     if not available_models:
        #         raise ValueError("VLLM server is running but no models are loaded.")
            
        #     # 2. 获取服务器真实使用的模型 ID
        #     server_model_id = available_models[0].id
            
        #     # 3. 打印调试信息，看看名字到底哪里不一样
        #     print(f"⚠️ Model Name Sync: Client requested '{self.model_string}'")
        #     print(f"⚠️ Model Name Sync: Server provided  '{server_model_id}'")
            
        #     # 4. 【关键】强制将客户端的模型名更新为服务器的真实 ID
        #     # 这样无论有没有 vllm- 前缀，有没有斜杠，都绝对不会 404
        #     self.model_string = server_model_id
        #     print(f"✅ Model name updated to: {self.model_string}")

        # except Exception as e:
        #     # 这里建议把 e 打印出来，方便调试
        #     raise ValueError(f"Failed to connect or sync with VLLM server: {e}")
        ####################################################
        
        # if self.client.models.list().data[0].id != self.model_string:
        #     raise ValueError(f"The VLLM server is running, but the model {self.model_string} is not available. Please check the model name and try again.")


    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, **kwargs):
        if isinstance(content, str):
            return self._generate_text(content, system_prompt=system_prompt, **kwargs)
        
        elif isinstance(content, list):
            if (not self.is_multimodal):
                raise NotImplementedError(f"Multimodal generation is only supported for {self.model_string}.")
            
            return self._generate_multimodal(content, system_prompt=system_prompt, **kwargs)
        
    def _generate_text(
        self, prompt, system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):

        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        if self.use_cache:
            cache_key = sys_prompt_arg + prompt
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none
        

        # Chat models without structured outputs
        response = self.client.chat.completions.create(
            model=self.model_string,
            messages=[
                {"role": "system", "content": sys_prompt_arg},
                {"role": "user", "content": prompt},
            ],
            frequency_penalty=0,
            presence_penalty=0,
            stop=None,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        response = response.choices[0].message.content

        if self.use_cache:
            self._save_cache(cache_key, response)
        return response

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)

    def _format_content(self, content: List[Union[str, bytes]]) -> List[dict]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                base64_image = base64.b64encode(item).decode('utf-8')
                formatted_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                })
            elif isinstance(item, str):
                formatted_content.append({
                    "type": "text",
                    "text": item
                })
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_multimodal(
        self, content: List[Union[str, bytes]], system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        formatted_content = self._format_content(content)

        if self.use_cache:
            cache_key = sys_prompt_arg + json.dumps(formatted_content)
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none


        response = self.client.chat.completions.create(
            model=self.model_string,
            messages=[
                {"role": "system", "content": sys_prompt_arg},
                {"role": "user", "content": formatted_content},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        response_text = response.choices[0].message.content

        if self.use_cache:
            self._save_cache(cache_key, response_text)
        return response_text
