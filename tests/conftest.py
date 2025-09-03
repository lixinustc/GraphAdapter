"""Shared pytest fixtures for the GraphCLIP project."""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock
import pytest
import torch
import numpy as np
from PIL import Image


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_image():
    """Create a sample PIL Image for testing."""
    # Create a simple RGB image
    image = Image.new('RGB', (224, 224), color=(128, 128, 128))
    return image


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    return torch.randn(1, 3, 224, 224)


@pytest.fixture
def mock_clip_model():
    """Mock CLIP model for testing."""
    model = Mock()
    model.encode_image.return_value = torch.randn(1, 512)
    model.encode_text.return_value = torch.randn(1, 512)
    model.logit_scale = torch.tensor(np.log(1/0.07))
    return model


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.MODEL = Mock()
    config.MODEL.BACKBONE = Mock()
    config.MODEL.BACKBONE.NAME = "RN50"
    config.DATASET = Mock()
    config.DATASET.NAME = "ImageNet"
    config.DATASET.ROOT = "/tmp/data"
    config.TRAINER = Mock()
    config.TRAINER.NAME = "GraphCLIP"
    config.OPTIM = Mock()
    config.OPTIM.LR = 0.002
    config.OPTIM.MAX_EPOCH = 50
    config.OPTIM.LR_SCHEDULER = "cosine"
    config.OPTIM.WARMUP_EPOCH = 1
    config.OPTIM.WARMUP_TYPE = "constant"
    config.OPTIM.WARMUP_CONS_LR = 1e-5
    return config


@pytest.fixture
def sample_text_tokens():
    """Create sample text tokens for testing."""
    return torch.randint(0, 1000, (1, 77))  # Standard CLIP text length


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing."""
    dataset = Mock()
    dataset.__len__ = Mock(return_value=100)
    dataset.__getitem__ = Mock(return_value={
        'image': torch.randn(3, 224, 224),
        'label': 0,
        'impath': '/fake/path/image.jpg'
    })
    return dataset


@pytest.fixture
def mock_dataloader():
    """Mock DataLoader for testing."""
    dataloader = Mock()
    # Mock iteration
    batch = {
        'image': torch.randn(4, 3, 224, 224),
        'label': torch.tensor([0, 1, 2, 3]),
        'impath': ['/fake/path/1.jpg', '/fake/path/2.jpg', '/fake/path/3.jpg', '/fake/path/4.jpg']
    }
    dataloader.__iter__ = Mock(return_value=iter([batch]))
    dataloader.__len__ = Mock(return_value=1)
    return dataloader


@pytest.fixture
def mock_optimizer():
    """Mock optimizer for testing."""
    optimizer = Mock()
    optimizer.zero_grad = Mock()
    optimizer.step = Mock()
    optimizer.state_dict = Mock(return_value={})
    optimizer.load_state_dict = Mock()
    return optimizer


@pytest.fixture
def mock_scheduler():
    """Mock learning rate scheduler for testing."""
    scheduler = Mock()
    scheduler.step = Mock()
    scheduler.get_last_lr = Mock(return_value=[0.001])
    return scheduler


@pytest.fixture
def device():
    """Get appropriate device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def clean_environment(monkeypatch):
    """Clean environment variables for tests."""
    # Remove potentially conflicting environment variables
    env_vars_to_remove = [
        'CUDA_VISIBLE_DEVICES',
        'WORLD_SIZE',
        'RANK',
        'LOCAL_RANK'
    ]
    for var in env_vars_to_remove:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = Mock()
    logger.info = Mock()
    logger.warning = Mock()
    logger.error = Mock()
    logger.debug = Mock()
    return logger


@pytest.fixture
def sample_class_names():
    """Sample class names for testing."""
    return ["cat", "dog", "bird", "car", "plane"]


@pytest.fixture
def sample_templates():
    """Sample text templates for testing."""
    return [
        "a photo of a {}.",
        "a painting of a {}.",
        "a sketch of a {}."
    ]