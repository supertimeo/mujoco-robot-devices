import mujoco
import pytest

import mujoco_robot_devices  # noqa: F401  (charge les plugins)


@pytest.fixture
def load():
    """Compile un MJCF et renvoie (modèle, données)"""

    def _load(xml: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
        model = mujoco.MjModel.from_xml_string(xml)
        return model, mujoco.MjData(model)

    return _load
