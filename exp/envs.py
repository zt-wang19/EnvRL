import os
from functools import partial

from omegaconf import OmegaConf


SUPPORTED_ENVS = "ALFWorld and WebShop"


def _debug_enabled():
    return os.environ.get("SPID_DEBUG_ENV_INIT", "").lower() in {"1", "true", "yes", "on"}


def _env_log(message):
    if _debug_enabled():
        print(f"[SPID-ENV] {message}", flush=True)


class SpidMixin:
    """Inject transition metadata used by the auxiliary SP/ID objectives."""

    def _augment_obs(self, obs, infos=None):
        num_envs = 0
        if obs.get("text") is not None:
            num_envs = len(obs["text"])
        elif obs.get("image") is not None:
            num_envs = len(obs["image"])
        elif obs.get("anchor") is not None:
            num_envs = len(obs["anchor"])

        obs["admissibles"] = self._extract_admissibles(num_envs, infos)

        if hasattr(self, "memory"):
            obs["history"] = [list(self.memory[i]) for i in range(num_envs)]

        return obs

    def _extract_admissibles(self, num_envs, infos=None):
        if hasattr(self, "envs") and hasattr(self.envs, "get_admissible_commands"):
            admissibles = self.envs.get_admissible_commands
            if len(admissibles) == num_envs:
                return admissibles

        if infos is None:
            return [[] for _ in range(num_envs)]

        admissibles = []
        for info in infos:
            if "valid" in info:
                admissibles.append(info.get("valid") or [])
            elif "available_actions" in info and hasattr(self, "format_avail_actions"):
                admissibles.append(self.format_avail_actions(info["available_actions"]))
            else:
                admissibles.append([])

        if len(admissibles) != num_envs:
            return [[] for _ in range(num_envs)]
        return admissibles


def _wrap_manager(base_manager):
    class SpidManager(base_manager, SpidMixin):
        def reset(self, kwargs):
            obs, infos = super().reset(kwargs)
            return self._augment_obs(obs, infos), infos

        def step(self, text_actions):
            next_obs, rewards, dones, infos = super().step(text_actions)
            return self._augment_obs(next_obs, infos), rewards, dones, infos

    return SpidManager


def _build_alfworld(config, group_n, resources_per_worker):
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.environments.env_package.alfworld import (
        alfworld_projection,
        build_alfworld_envs,
    )

    if config.env.env_name not in {"alfworld/AlfredThorEnv", "alfworld/AlfredTWEnv"}:
        raise ValueError(f"Unsupported ALFWorld environment: {config.env.env_name}")

    alf_config_path = os.path.join(
        os.path.dirname(__file__),
        "../agent_system/environments/env_package/alfworld/configs/config_tw.yaml",
    )
    if not os.path.exists(alf_config_path):
        alf_config_path = "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"

    env_kwargs = {
        "eval_dataset": config.env.alfworld.eval_dataset,
    }

    envs = build_alfworld_envs(
        alf_config_path,
        config.env.seed,
        config.data.train_batch_size,
        group_n,
        is_train=True,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
    )
    val_envs = build_alfworld_envs(
        alf_config_path,
        config.env.seed + 1000,
        config.data.val_batch_size,
        1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
    )

    manager_cls = _wrap_manager(AlfWorldEnvironmentManager)
    return (
        manager_cls(envs, partial(alfworld_projection), config),
        manager_cls(val_envs, partial(alfworld_projection), config),
    )


def _build_webshop(config, group_n, resources_per_worker):
    from agent_system.environments.env_manager import WebshopEnvironmentManager
    from agent_system.environments.env_package.webshop import (
        build_webshop_envs,
        webshop_projection,
    )

    data_root = os.path.join(
        os.path.dirname(__file__),
        "../agent_system/environments/env_package/webshop/webshop/data",
    )
    if config.env.webshop.use_small:
        file_path = os.path.join(data_root, "items_shuffle_1000.json")
        attr_path = os.path.join(data_root, "items_ins_v2_1000.json")
    else:
        file_path = os.path.join(data_root, "items_shuffle.json")
        attr_path = os.path.join(data_root, "items_ins_v2.json")

    env_kwargs = {
        "observation_mode": "text",
        "num_products": None,
        "human_goals": config.env.webshop.human_goals,
        "file_path": file_path,
        "attr_path": attr_path,
    }

    envs = build_webshop_envs(
        seed=config.env.seed,
        env_num=config.data.train_batch_size,
        group_n=group_n,
        is_train=True,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
    )
    val_envs = build_webshop_envs(
        seed=config.env.seed + 1000,
        env_num=config.data.val_batch_size,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
    )

    manager_cls = _wrap_manager(WebshopEnvironmentManager)
    return (
        manager_cls(envs, partial(webshop_projection), config),
        manager_cls(val_envs, partial(webshop_projection), config),
    )


def make_envs(config):
    """Build SPID-enabled train/validation environment managers."""
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(
        config.env.resources_per_worker,
        resolve=True,
    )
    env_name_lower = config.env.env_name.lower()
    _env_log(
        f"make_envs dispatch env_name={config.env.env_name} group_n={group_n} "
        f"train_batch_size={config.data.train_batch_size} "
        f"val_batch_size={config.data.val_batch_size} "
        f"resources_per_worker={resources_per_worker}"
    )

    if "alfworld" in env_name_lower:
        return _build_alfworld(config, group_n, resources_per_worker)
    if "webshop" in env_name_lower:
        return _build_webshop(config, group_n, resources_per_worker)

    raise ValueError(
        f"Unsupported environment '{config.env.env_name}'. "
        f"This open-source SPID release keeps {SUPPORTED_ENVS}; archived "
        "experimental environments are under legacy/."
    )
