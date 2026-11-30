"""One-off golden: the config codec refactor keeps every hydrated config.

The hashes are the master (3cbcd97) ``EpiForecasterConfig.load`` results for each
EpiForecaster YAML under ``configs/`` and for each campaign condition, with and
without the smoke overrides. Remove this file after the refactor.
"""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from models.configs import EpiForecasterConfig
from scripts.hpo.ablation_worker import _as_cli_overrides, load_campaign

GOLDEN = {
    "configs/production_only/train_epifor_mn5_full.yaml": (
        "3ae10e541d05cd3c4598a6ae5c00b4bb273ea64e759999fc94fdd5722318839b"
    ),
    "configs/production_only/train_epifor_mn5_synth_pretrain_reactive_n400.yaml": (
        "bcacae42ba90c73bfd70cf83975f3a00c546064b60ad7be0ed19406e8cc601a0"
    ),
    "configs/train_epifor_smoke.yaml": (
        "ee0237e02d1675957b2364f1c134ddb730636921f8d4cfaf3b4b65fd1c8b7365"
    ),
    "configs/campaigns/ablation_default_v2.yaml::baseline": (
        "3ae10e541d05cd3c4598a6ae5c00b4bb273ea64e759999fc94fdd5722318839b"
    ),
    "configs/campaigns/ablation_default_v2.yaml::baseline::smoke": (
        "dbad3976125e0c5b053f21571d8eac4cd3b77a5ab9319d7f898d5f345ca43ce5"
    ),
    "configs/campaigns/ablation_default_v2.yaml::mobility:off": (
        "f16022ccdc879117b085dad1076c36a7cd500dd92132d21061a293ea434b7b8f"
    ),
    "configs/campaigns/ablation_default_v2.yaml::mobility:off::smoke": (
        "90006a1b9899b50843f68f8eada78cc5bfd152b3b64c1403ed02fa8190c004cd"
    ),
    "configs/campaigns/ablation_default_v2.yaml::mobility:spatial_queen": (
        "9e3348541111172b26b55f638e189df0f39cfdc899ffaabfdf9aa521a98eebbf"
    ),
    "configs/campaigns/ablation_default_v2.yaml::mobility:spatial_queen::smoke": (
        "d5d5bbf528a8f35a6320d37768fc1f72ae619deae81f68993e4c94f754614c1e"
    ),
    "configs/campaigns/ablation_default_v2.yaml::regions:off": (
        "f9dd38349f97b6f5c5d3f593eab435a81c48221708624604caa30b26636cce9e"
    ),
    "configs/campaigns/ablation_default_v2.yaml::regions:off::smoke": (
        "501f650fa978385b6bd6ef806fc8d8e25193f5f24337e3eaf099bdacb2be91ba"
    ),
    "configs/campaigns/ablation_default_v2.yaml::context:off": (
        "0d79fc29bb393c5ed9fc7c153c43df49ef56585a43fc7427478286d5a3b8a68a"
    ),
    "configs/campaigns/ablation_default_v2.yaml::context:off::smoke": (
        "52d83d909dc29999463b321d3752b04f026e1b0029182814441e8d5b5f766a7f"
    ),
    "configs/campaigns/ablation_default_v2.yaml::context:spatial_queen": (
        "682343f3dc6e7110dc45203169b33dcacde799505e51f0a34b55e4e28c41ccac"
    ),
    "configs/campaigns/ablation_default_v2.yaml::context:spatial_queen::smoke": (
        "9b70e2bb597952c43309db06fb6d290ca80155f457edb7443e8b82c23b5ce8ed"
    ),
    "configs/campaigns/ablation_default_v2.yaml::residual:off": (
        "32dd8a1fb8624d4c22c7522002c5719d3d392ec1bc612580c042573e31a35b64"
    ),
    "configs/campaigns/ablation_default_v2.yaml::residual:off::smoke": (
        "f7b3dd138527e8171ad5ad39370fc698d096638416a8108fa06fce1c674648b8"
    ),
    "configs/campaigns/ablation_default_v2.yaml::loss:crps": (
        "0388b04e4ced7c9084ea52206fdb3219cc212003786e7ed9c477379ea7c2d2bf"
    ),
    "configs/campaigns/ablation_default_v2.yaml::loss:crps::smoke": (
        "328bd943f6bd3e6da22ca1e30b495fe0e131063e042c1bddc9ef91f09e70ad76"
    ),
    "configs/campaigns/ablation_default_v2.yaml::gradnorm:crps": (
        "0376788a552e9262f087fa110989ba9d4d7a3ead9866fbeca5e1bbb6bc45a567"
    ),
    "configs/campaigns/ablation_default_v2.yaml::gradnorm:crps::smoke": (
        "5df0f754ab118dce11f998235907e3947094d94df3ef39f3ea8d64d92e1a0ba3"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:ww:aux": (
        "d12d4a7e70f4ffd95588275e8e3741d6efafed83a6b13d558c823d18f1a3745b"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:ww:aux::smoke": (
        "5d73b9948cdb8e9c5782e9e79d9c0de89d93ee6f04217efa665d28d9b2310a44"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:ww:proxy": (
        "0905e53e49c76abfea0c6b0f9139a052634f1386a03ded9d68d1e46f6149b5ca"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:ww:proxy::smoke": (
        "9340bc2f54fc63c925daa535e87bc59e7242365ee1d63345d8c0405f1aaaac91"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:ww:off": (
        "39b9ae5960661debdca02a69a73dc4a6bc10861d329edeb587a076153c3c2512"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:ww:off::smoke": (
        "b5938702a9e7c2bc1647808b696da6b7e74a8b6de9137f6c538e2c9f17bc8cd3"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:cases:aux": (
        "fb46960d17b34d058e40631502088f5d1e0ad12cb95541d8b80dd04bc86ef1ef"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:cases:aux::smoke": (
        "5a98d47c81a05204d0aa573efa682941c77935627680f1cc87dc961277e0ba4f"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:cases:proxy": (
        "64fe16743ae1d726db6da604297893c98d65dc4fdf08c41f156c640225a64dd5"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:cases:proxy::smoke": (
        "d45c1b94a7fcf04b3083539657076e7ca8c09db42b35153401e1e3fdb4eaed53"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:cases:off": (
        "405b5f362ebcc03d9346732ac76af760a08ad6c09e7b146cfbf60768fc6d2daf"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:cases:off::smoke": (
        "d4ff60e73f3e43ec137f3bfa3279c0593f7935bb5467ae12984afd3101ae4649"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:hosp:aux": (
        "f9c9e2f62fcf2c3e475547466b4a8e531b28a629309a2a5a77c6e8d26566f59f"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:hosp:aux::smoke": (
        "ce9025ab2d4fb0ae79744cd9ba6accbcc99982893ca3c90a1aed7cb899bfb92c"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:hosp:proxy": (
        "92ae8fa7fb738490a38b58331ec513dbb146bb92c6fde26a83e60ef325ee0f80"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:hosp:proxy::smoke": (
        "7c2250d72d49f8fc71dbce16adda1a9c6ba90ade980cc5371d4efed39d8d17fb"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:hosp:off": (
        "8f9e5676a6a688b2d9c4f73ac8eba10983ceeb69dfabde967b77ab17331b669b"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:hosp:off::smoke": (
        "22de83eb39a653f26abf7de580a3d78a73f62609ba4e069f27f2b12c48e7c1f7"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:deaths:aux": (
        "9c6ea84c1f6c27db605069d0052ac4a31d766dba7124ef91b6396714f4191c79"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:deaths:aux::smoke": (
        "4eecde6956eb5b18fe91d79391760612e2305cc4c8d20fe62cedd2d7a6af494c"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:deaths:proxy": (
        "7e27bd451f8113f274f09a74b043139836271ec18212e82389f8f54392a3e72f"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:deaths:proxy::smoke": (
        "251f34a8ade8c36097dc887ed68c07f3ca1beedf3a4265d10f37f80f62c4eefd"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:deaths:off": (
        "1fb3950a7b99a6471761d84e341d7ee15c2e966a523ddb0a621240e078e6c07c"
    ),
    "configs/campaigns/ablation_default_v2.yaml::sig:deaths:off::smoke": (
        "2d3a45340cb6b8e151d9a910264ce635983e47014c3c2ff1aa001d98fcd86a40"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:fixed": (
        "425a6ddd90e78aacf55dd48ad66264111f6f153cdd9d77410d1d6b5163f3f993"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:fixed::smoke": (
        "d962d15d041fcf2253726a2d31481514762a50932f52d2c89e9048db819b1bf5"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:ww:gamma": (
        "8ed52b264e0f985560727300a8f716f4b9bd1715ceba519f7b6f059ee8fb07c4"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:ww:gamma::smoke": (
        "c71d35c4bea590392ea1922d2d9401cd06a826d4685729f577d355cf9df4fb26"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:hosp:gamma": (
        "714d23e55e6fe4780575aac6c182a8cfa4e7d54afb6714a56d43613bdee834e6"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:hosp:gamma::smoke": (
        "3abe206aa2175d002bf81972b5555a34b1ea496d9bf7df42ab58989ec70775a9"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:cases:gamma": (
        "4bed2a83a78cf5ee2ae22d262b443bf218400d596b7dccb4cfdb9f9866604f09"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:cases:gamma::smoke": (
        "5c4f930cd1306e81557ddb50f343956f527afe94073f2cf049731153a33644ce"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:deaths:gamma": (
        "3ea4bed0c1571b0536f926c5e86d3718d70038ab34f2e35304fead1813834b02"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:deaths:gamma::smoke": (
        "6afa1eff7a10461efb194e9156f4bbdd0c89c2357570bf010cbd4ba6236d8fbe"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:clinical:gamma": (
        "8fdf147e1dcf650df1a1f3048c002fc070af75376007e7ba820eb739330b1f80"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:clinical:gamma::smoke": (
        "af03a48b6ee59427909faad159d72e0e109d3bc27547b10532337fd3d90f7d85"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:all:mlp": (
        "0623d2b4ea41259dcc8b139f6efb822fd9b400bf5bf56b6b26659be7e48395e5"
    ),
    "configs/campaigns/ablation_default_v2.yaml::kernel:all:mlp::smoke": (
        "cf1992cb02232569439a4a49cf5885848719a5d2a699ebd90204207ba8eecc13"
    ),
    "configs/campaigns/ablation_smoke_v1.yaml::baseline": (
        "862732f61de907e7cafb9c18471464f5682809c89563712c10927e7ece90822f"
    ),
    "configs/campaigns/ablation_smoke_v1.yaml::residual:off": (
        "ac55b13033ec57ebc4e57572408bbd2f1769eda6f5dfd06a7da0e2323c4e2e0a"
    ),
}


def _digest(config: EpiForecasterConfig) -> str:
    text = json.dumps(config.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _hydrated() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(Path("configs").rglob("*.yaml")):
        if path.parent.name == "campaigns":
            continue
        raw = yaml.safe_load(path.read_text())
        if isinstance(raw, dict) and "training" in raw and "model" in raw:
            out[str(path)] = _digest(EpiForecasterConfig.load(path))
    for path in sorted(Path("configs/campaigns").glob("*.yaml")):
        campaign = load_campaign(path)
        base = str(campaign.base_config)
        for condition in campaign.conditions:
            overrides = _as_cli_overrides(campaign.fixed_overrides) + (
                _as_cli_overrides(condition.overrides)
            )
            key = f"{path}::{condition.name}"
            out[key] = _digest(EpiForecasterConfig.load(base, overrides=overrides))
            if campaign.smoke_overrides:
                smoke = overrides + _as_cli_overrides(campaign.smoke_overrides)
                out[f"{key}::smoke"] = _digest(
                    EpiForecasterConfig.load(base, overrides=smoke)
                )
    return out


@pytest.mark.epiforecaster
def test_every_repository_config_hydrates_as_on_master() -> None:
    assert _hydrated() == GOLDEN
