"""ASR model selection: hardware default, explicit configuration, and CPU fallback."""
import sys
import types
import unittest
from unittest.mock import patch

from collectkb import analysis


class WhisperSelectionTests(unittest.TestCase):
    def test_cuda_defaults_to_large_v3_turbo(self):
        with patch.object(analysis, 'settings', return_value={}), \
             patch.object(analysis, 'whisper_device', return_value='cuda'):
            self.assertEqual(analysis.whisper_model(), 'large-v3-turbo')

    def test_cpu_defaults_to_small(self):
        with patch.object(analysis, 'settings', return_value={}), \
             patch.object(analysis, 'whisper_device', return_value='cpu'):
            self.assertEqual(analysis.whisper_model(), 'small')

    def test_explicit_model_name_wins(self):
        with patch.object(analysis, 'settings', return_value={'whisper_model': 'medium'}), \
             patch.object(analysis, 'whisper_device', return_value='cuda'):
            self.assertEqual(analysis.whisper_model(), 'medium')

    def test_explicit_directory_wins(self):
        with patch.object(analysis, 'settings',
                          return_value={'whisper_model_path': str(analysis.Path(analysis.__file__).parent),
                                        'whisper_model': 'medium'}):
            self.assertNotEqual(analysis.whisper_model(), 'medium')

    def test_compute_type_follows_device(self):
        with patch.object(analysis, 'settings', return_value={}), \
             patch.object(analysis, 'whisper_device', return_value='cuda'):
            self.assertEqual(analysis.whisper_options()[1], 'float16')
        with patch.object(analysis, 'settings', return_value={}), \
             patch.object(analysis, 'whisper_device', return_value='cpu'):
            self.assertEqual(analysis.whisper_options()[1], 'int8')

    def test_explicit_compute_type_wins(self):
        with patch.object(analysis, 'settings', return_value={'whisper_compute_type': 'int8_float16'}), \
             patch.object(analysis, 'whisper_device', return_value='cuda'):
            self.assertEqual(analysis.whisper_options()[1], 'int8_float16')

    def test_gpu_load_failure_falls_back_to_cpu_small(self):
        calls = []

        class FakeModel:
            def __init__(self, name, **kwargs):
                calls.append((name, kwargs.get('device'), kwargs.get('compute_type')))
                if kwargs.get('device') == 'cuda':
                    raise RuntimeError('CUDA unavailable')
                self.name = name

        fake_fw = types.SimpleNamespace(WhisperModel=FakeModel)
        with patch.dict(sys.modules, {'faster_whisper': fake_fw}), \
             patch.object(analysis, 'settings', return_value={}), \
             patch.object(analysis, 'whisper_device', return_value='cuda'), \
             patch.object(analysis, 'prepare_cuda'):
            model, device, compute = analysis.load_whisper()
        self.assertEqual((device, compute), ('cpu', 'int8'))
        self.assertEqual(calls[-1][0], 'small')

    def test_force_cpu_keeps_the_named_model(self):
        calls = []

        class FakeModel:
            def __init__(self, name, **kwargs):
                calls.append((name, kwargs.get('device')))

        fake_fw = types.SimpleNamespace(WhisperModel=FakeModel)
        with patch.dict(sys.modules, {'faster_whisper': fake_fw}):
            analysis.load_whisper('small', force_cpu=True)
        self.assertEqual(calls, [('small', 'cpu')])


if __name__ == '__main__':
    unittest.main()
