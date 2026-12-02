import sys
import unittest
from unittest import mock

#sys.path.insert(0, '../airllm')

from airllm.auto_model import AutoModel



class TestAutoModel(unittest.TestCase):
    def setUp(self):
        pass
    def tearDown(self):
        pass

    def test_auto_model_should_return_correct_model(self):
        mapping_dict = {
            'LlamaForCausalLM': 'AirLLMBaseModel',
            'QWenLMHeadModel': 'AirLLMQWen',
            'InternLMForCausalLM': 'AirLLMInternLM',
            'ChatGLMForConditionalGeneration': 'AirLLMChatGLM',
            'BaichuanForCausalLM': 'AirLLMBaichuan',
            'MistralForCausalLM': 'AirLLMBaseModel',
            'MixtralForCausalLM': 'AirLLMBaseModel',
        }

        for architecture, expected in mapping_dict.items():
            with mock.patch.object(AutoModel, "get_architecture", return_value=architecture):
                _, cls = AutoModel.get_module_class("unused/model")
                self.assertEqual(cls, expected, f"expecting {expected}")

