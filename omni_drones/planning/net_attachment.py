"""Transport connector profiles shared by the simulator and offline models."""

from pathlib import Path
from typing import NamedTuple

import yaml

TIP_WARNING = .110


class Attachment(NamedTuple):
    stiffness: float
    damping: float
    max_force: float
    allocation_limit: float


with (Path(__file__).resolve().parents[2]/'cfg/task/NetTransport.yaml').open() as stream:
    PROFILES = {key: Attachment(**values) for key,values in yaml.safe_load(stream)['attachment_profiles'].items()}


def profile(config):
    return PROFILES[str(config.get('attachment_profile','A'))]


def payload_mass(config):
    return float(config.get('payload_mass',.2)) if config['mode']=='loaded' else 0.
