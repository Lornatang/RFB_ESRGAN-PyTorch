import contextlib
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep CPU tests independent of the optional logging dependency.
if "torch.utils.tensorboard" not in sys.modules:
    tensorboard_stub = types.ModuleType("torch.utils.tensorboard")

    class _SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

    tensorboard_stub.SummaryWriter = _SummaryWriter
    sys.modules["torch.utils.tensorboard"] = tensorboard_stub

import config
import train_rfbesrgan
import train_rfbesrnet


class _FakeScaler:
    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass


@contextlib.contextmanager
def _null_autocast(*args, **kwargs):
    yield


def _fake_amp():
    return types.SimpleNamespace(autocast=_null_autocast, GradScaler=_FakeScaler)


@contextlib.contextmanager
def _patched_attrs(obj, **attrs):
    missing = object()
    old = {name: getattr(obj, name, missing) for name in attrs}
    for name, value in attrs.items():
        setattr(obj, name, value)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is missing:
                delattr(obj, name)
            else:
                setattr(obj, name, value)


class _TemporaryCwd:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.previous = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc):
        os.chdir(self.previous)


class _FakePrefetcher:
    def __init__(self, batches):
        self.batches = batches
        self._iterator = iter(self.batches)

    def __len__(self):
        return len(self.batches)

    def reset(self):
        self._iterator = iter(self.batches)

    def next(self):
        try:
            return next(self._iterator)
        except StopIteration:
            return None


class _ScalarGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x * self.weight


class _MeanDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x.mean(dim=(1, 2, 3)).unsqueeze(1) + self.bias


class _Writer:
    def add_scalar(self, *args, **kwargs):
        pass


def _zero_content(sr, hr):
    return torch.zeros((), dtype=sr.dtype, device=sr.device)


class GeneratorAdversarialLossRegressionTest(unittest.TestCase):
    def test_generator_gradient_rewards_higher_discriminator_score_for_fake_images(self):
        # D(x) = mean(x) is fixed (lr=0). lr images are 1, HR images are 2 and
        # the generator starts at output 0, so D(SR)=0 and D(HR)=2. The correct
        # relativistic generator objective must have a negative gradient w.r.t.
        # the generator output (gradient descent raises D(SR)); the reversed
        # labels produce a positive gradient that lowers D(SR) instead.
        device = torch.device("cpu")
        generator = _ScalarGenerator()
        discriminator = _MeanDiscriminator()
        g_optimizer = torch.optim.SGD(generator.parameters(), lr=0.0)
        d_optimizer = torch.optim.SGD(discriminator.parameters(), lr=0.0)
        batch = {
            "lr": torch.ones(1, 1, 2, 2, dtype=torch.float32),
            "hr": torch.full((1, 1, 2, 2), 2.0, dtype=torch.float32),
        }
        prefetcher = _FakePrefetcher([batch])
        with _patched_attrs(
            config,
            device=device,
            pixel_weight=0.0,
            content_weight=0.0,
            adversarial_weight=1.0,
            print_frequency=1,
        ), mock.patch.object(train_rfbesrgan, "amp", _fake_amp()):
            train_rfbesrgan.train(
                discriminator, generator, prefetcher,
                nn.L1Loss(), _zero_content, nn.BCEWithLogitsLoss(),
                d_optimizer, g_optimizer, 0, _FakeScaler(), _Writer(),
            )
        grad = generator.weight.grad
        self.assertIsNotNone(grad)
        self.assertLess(grad.item(), 0.0,
                        "generator adversarial gradient must push D(SR) upward (more real)")


class _DummyOptimizer:
    def __init__(self):
        self.parameter = nn.Parameter(torch.zeros(1))

    def state_dict(self):
        return {}

    def step(self):
        pass


class _DummyScheduler:
    def step(self):
        pass

    def state_dict(self):
        return {}


class _IQA(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def to(self, *args, **kwargs):
        return self


class ValidationSelectionRegressionTest(unittest.TestCase):
    METRICS = {
        0: {"Valid": (10.0, 0.50), "Test": (99.0, 0.99)},
        1: {"Valid": (12.0, 0.60), "Test": (1.0, 0.10)},
    }

    def _run_main(self, module, is_gan):
        validate_calls = []

        def fake_validate(model, prefetcher, epoch, writer, psnr_model, ssim_model, mode):
            validate_calls.append((epoch, mode))
            return self.METRICS[epoch][mode]

        if is_gan:
            built_models = (nn.Linear(1, 1), nn.Linear(1, 1))
            losses = (nn.L1Loss(), nn.L1Loss(), nn.BCEWithLogitsLoss())
            optimizers = (_DummyOptimizer(), _DummyOptimizer())
            schedulers = (_DummyScheduler(), _DummyScheduler())
        else:
            built_models = nn.Linear(1, 1)
            losses = nn.L1Loss()
            optimizers = _DummyOptimizer()
            schedulers = _DummyScheduler()

        with tempfile.TemporaryDirectory() as tmp:
            with _TemporaryCwd(tmp), _patched_attrs(
                config,
                device=torch.device("cpu"),
                epochs=2,
                exp_name="regression",
                upscale_factor=16,
                only_test_y_channel=True,
                resume="",
                resume_d="",
                resume_g="",
            ), mock.patch.object(module, "load_dataset", return_value=(object(), object(), object())), \
                    mock.patch.object(module, "build_model", return_value=built_models), \
                    mock.patch.object(module, "define_loss", return_value=losses), \
                    mock.patch.object(module, "define_optimizer", return_value=optimizers), \
                    mock.patch.object(module, "define_scheduler", return_value=schedulers), \
                    mock.patch.object(module, "validate", side_effect=fake_validate), \
                    mock.patch.object(module, "PSNR", _IQA), \
                    mock.patch.object(module, "SSIM", _IQA), \
                    mock.patch.object(module, "SummaryWriter", lambda *a, **k: _Writer()), \
                    mock.patch.object(module, "train", mock.Mock()), \
                    mock.patch.object(module, "amp", _fake_amp()):
                module.main()
            self.assertEqual(validate_calls, [(0, "Valid"), (0, "Test"), (1, "Valid"), (1, "Test")])
            checkpoints = {}
            checkpoint_path = os.path.join(tmp, "results", "regression", "g_best.pth.tar")
            checkpoints["g_best"] = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if is_gan:
                d_checkpoint_path = os.path.join(tmp, "results", "regression", "d_best.pth.tar")
                checkpoints["d_best"] = torch.load(d_checkpoint_path, map_location="cpu", weights_only=False)
            epoch2_path = os.path.join(tmp, "samples", "regression", "g_epoch_2.pth.tar")
            checkpoints["g_epoch_2"] = torch.load(epoch2_path, map_location="cpu", weights_only=False)
        return checkpoints

    def test_rfbesrnet_best_checkpoint_and_metrics_follow_valid_not_test(self):
        checkpoints = self._run_main(train_rfbesrnet, is_gan=False)
        self.assertAlmostEqual(checkpoints["g_best"]["best_psnr"], 12.0)
        self.assertAlmostEqual(checkpoints["g_best"]["best_ssim"], 0.60)
        self.assertAlmostEqual(checkpoints["g_epoch_2"]["best_psnr"], 12.0)
        self.assertAlmostEqual(checkpoints["g_epoch_2"]["best_ssim"], 0.60)

    def test_rfbesrgan_best_checkpoint_and_metrics_follow_valid_not_test(self):
        checkpoints = self._run_main(train_rfbesrgan, is_gan=True)
        for name in ("g_best", "d_best", "g_epoch_2"):
            self.assertAlmostEqual(checkpoints[name]["best_psnr"], 12.0, msg=name)
            self.assertAlmostEqual(checkpoints[name]["best_ssim"], 0.60, msg=name)


if __name__ == "__main__":
    unittest.main()
