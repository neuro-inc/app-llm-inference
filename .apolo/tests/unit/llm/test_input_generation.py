import base64
import json
from unittest.mock import AsyncMock

from apolo_app_types_fixtures.constants import (
    APP_ID,
    APP_SECRETS_NAME,
    CPU_POOL,
    DEFAULT_NAMESPACE,
)
from apolo_apps_llm_inference import VLLMInferenceInputs
from apolo_apps_llm_inference.inputs_processor import VLLMInferenceInputsProcessor

from apolo_app_types import HuggingFaceToken
from apolo_app_types.app_types import AppType
from apolo_app_types.helm.apps.common import (
    APOLO_ORG_LABEL,
    APOLO_PROJECT_LABEL,
    APOLO_STORAGE_LABEL,
    _get_match_expressions,
)
from apolo_app_types.helm.apps.llm import KEDA_HTTP_PROXY_SERVICE
from apolo_app_types.protocols.common import (
    ApoloAuth,
    ApoloFilesPath,
    ContainerImage,
    IngressHttp,
    Preset,
)
from apolo_app_types.protocols.common.autoscaling import (
    AutoscalingKedaHTTP,
    RequestRateConfig,
)
from apolo_app_types.protocols.common.containers import DockerConfigModel
from apolo_app_types.protocols.common.hugging_face import (
    HuggingFaceCache,
    HuggingFaceModel,
    HuggingFaceModelDetailDynamic,
)
from apolo_app_types.protocols.common.secrets_ import ApoloSecret
from apolo_app_types.protocols.github import GithubImageRegistryAuth


async def test_values_llm_generation_cpu(setup_clients, mock_get_preset_cpu):
    hf_token = "test3"
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(
                name="cpu-large",
            ),
            ingress_http=IngressHttp(),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key=hf_token)
                ),
            ),
            tokenizer_hf_name="test_tokenizer",
            server_extra_args=["--flag1.1 --flag1.2", "--flag2", "--flag3"],
        ),
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    assert helm_params["serverExtraArgs"] == [
        "--flag1.1 --flag1.2",
        "--flag2",
        "--flag3",
    ]
    assert helm_params["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]["nodeSelectorTerms"][0]["matchExpressions"] == _get_match_expressions([CPU_POOL])
    assert helm_params["ingress"] == {
        "className": "traefik",
        "enabled": True,
        "grpc": {
            "enabled": False,
        },
        "hosts": [
            {
                "host": f"{AppType.LLMInference.value}--{APP_ID}.apps.some.org.neu.ro",
                "paths": [{"path": "/", "pathType": "Prefix", "portName": "http"}],
            }
        ],
        "annotations": {
            "traefik.ingress.kubernetes.io/router.middlewares": (
                "platform-platform-control-plane-ingress-auth@kubernetescrd,"
                "platform-platform-control-plane-token-filter@kubernetescrd"
            )
        },
    }
    assert helm_params["tolerations"] == [
        {
            "effect": "NoSchedule",
            "key": "platform.neuromation.io/job",
            "operator": "Exists",
        },
        {
            "effect": "NoExecute",
            "key": "node.kubernetes.io/not-ready",
            "operator": "Exists",
            "tolerationSeconds": 300,
        },
        {
            "effect": "NoExecute",
            "key": "node.kubernetes.io/unreachable",
            "operator": "Exists",
            "tolerationSeconds": 300,
        },
    ]
    assert "HUGGING_FACE_HUB_TOKEN" in helm_params["env"]
    assert helm_params["env"]["HUGGING_FACE_HUB_TOKEN"] == {
        "valueFrom": {"secretKeyRef": {"name": "apps-secrets", "key": "test3"}}
    }


async def test_values_llm_generation_with_image_pull_secret(
    setup_clients, mock_get_preset_cpu
):
    input_processor = VLLMInferenceInputsProcessor(client=setup_clients)
    dockerconfigjson = "base64-encoded-docker-config"

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="cpu-large"),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
            ),
            docker_image_config=ContainerImage(
                repository="registry.example.com/private/vllm",
                tag="latest",
                imagepullsecret=DockerConfigModel(filecontents=dockerconfigjson),
            ),
        ),
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    assert helm_params["dockerconfigjson"] == dockerconfigjson
    assert helm_params["image"] == {
        "pullPolicy": "IfNotPresent",
        "repository": "registry.example.com/private/vllm",
        "tag": "latest",
    }


async def test_values_llm_generation_with_github_image_pull_secret(
    setup_clients, mock_get_preset_cpu
):
    input_processor = VLLMInferenceInputsProcessor(client=setup_clients)
    setup_clients.secrets.get = AsyncMock(return_value=b"github-token\n")

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="cpu-large"),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
            ),
            docker_image_config=ContainerImage(
                repository="ghcr.io/example/private-vllm",
                imagepullsecret=GithubImageRegistryAuth(
                    username="octocat",
                    token=ApoloSecret(key="github-registry-token"),
                ),
            ),
        ),
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    dockerconfig = json.loads(
        base64.b64decode(helm_params["dockerconfigjson"]).decode()
    )
    expected_auth = base64.b64encode(b"octocat:github-token").decode()
    assert dockerconfig == {"auths": {"ghcr.io": {"auth": expected_auth}}}
    setup_clients.secrets.get.assert_awaited_once_with(key="github-registry-token")


async def test_values_llm_generation_gpu(setup_clients, mock_get_preset_gpu):
    hf_token = "test3"
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(
                name="gpu-small",
            ),
            ingress_http=IngressHttp(),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key=hf_token)
                ),
            ),
            tokenizer_hf_name="test_tokenizer",
            server_extra_args=["--flag1.1 --flag1.2", "--flag2", "--flag3"],
        ),
        apolo_client=apolo_client,
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    assert helm_params == {
        "serverExtraArgs": ["--flag1.1 --flag1.2", "--flag2", "--flag3"],
        "model": {"modelHFName": "test", "tokenizerHFName": "test_tokenizer"},
        "llm": {"modelHFName": "test", "tokenizerHFName": "test_tokenizer"},
        "env": {
            "HUGGING_FACE_HUB_TOKEN": {
                "valueFrom": {"secretKeyRef": {"name": "apps-secrets", "key": hf_token}}
            }
        },
        "preset_name": "gpu-small",
        "resources": {
            "requests": {"cpu": "2000.0m", "memory": "0M", "nvidia.com/gpu": "1"},
            "limits": {"cpu": "2000.0m", "memory": "0M", "nvidia.com/gpu": "1"},
        },
        "tolerations": [
            {
                "effect": "NoSchedule",
                "key": "platform.neuromation.io/job",
                "operator": "Exists",
            },
            {
                "effect": "NoExecute",
                "key": "node.kubernetes.io/not-ready",
                "operator": "Exists",
                "tolerationSeconds": 300,
            },
            {
                "effect": "NoExecute",
                "key": "node.kubernetes.io/unreachable",
                "operator": "Exists",
                "tolerationSeconds": 300,
            },
            {"effect": "NoSchedule", "key": "nvidia.com/gpu", "operator": "Exists"},
        ],
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {
                            "matchExpressions": [
                                {
                                    "key": "platform.neuromation.io/nodepool",
                                    "operator": "In",
                                    "values": ["gpu_pool"],
                                }
                            ]
                        }
                    ]
                }
            }
        },
        "ingress": {
            "grpc": {"enabled": False},
            "enabled": True,
            "className": "traefik",
            "hosts": [
                {
                    "host": f"{AppType.LLMInference.value}--"
                    f"{APP_ID}.apps.some.org.neu.ro",
                    "paths": [{"path": "/", "pathType": "Prefix", "portName": "http"}],
                }
            ],
            "annotations": {
                "traefik.ingress.kubernetes.io/router.middlewares": (
                    "platform-platform-control-plane-ingress-auth@kubernetescrd,"
                    "platform-platform-control-plane-token-filter@kubernetescrd"
                )
            },
        },
        "podAnnotations": {},
        "podExtraLabels": {},
        "modelDownload": {"hookEnabled": False, "initEnabled": True},
        "cache": {"enabled": True},
        "gpuProvider": "nvidia",
        "nvidiaImage": {
            "pullPolicy": "IfNotPresent",
            "repository": "vllm/vllm-openai",
            "tag": "v0.26.0",
        },
        "podLabels": {
            "platform.apolo.us/component": "app",
            "platform.apolo.us/preset": "gpu-small",
        },
        "apolo_app_id": APP_ID,
        "envNvidia": {
            "PATH": "/usr/local/cuda/bin:/usr/local/sbin:"
            "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$(PATH)",
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:"
            "/usr/local/nvidia/lib64:$(LD_LIBRARY_PATH)",
        },
    }


async def test_values_llm_generation_cpu_apolo_secret(
    setup_clients, mock_get_preset_cpu
):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(
                name="cpu-large",
            ),
            ingress_http=IngressHttp(),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key="hf_token")
                ),
            ),
            tokenizer_hf_name="test_tokenizer",
            server_extra_args=["--flag1.1 --flag1.2", "--flag2", "--flag3"],
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    assert helm_params["serverExtraArgs"] == [
        "--flag1.1 --flag1.2",
        "--flag2",
        "--flag3",
    ]
    assert helm_params["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]["nodeSelectorTerms"][0]["matchExpressions"] == _get_match_expressions([CPU_POOL])
    assert helm_params["ingress"] == {
        "className": "traefik",
        "enabled": True,
        "grpc": {
            "enabled": False,
        },
        "hosts": [
            {
                "host": f"{AppType.LLMInference.value}--{APP_ID}.apps.some.org.neu.ro",
                "paths": [{"path": "/", "pathType": "Prefix", "portName": "http"}],
            }
        ],
        "annotations": {
            "traefik.ingress.kubernetes.io/router.middlewares": (
                "platform-platform-control-plane-ingress-auth@kubernetescrd,"
                "platform-platform-control-plane-token-filter@kubernetescrd"
            )
        },
    }
    assert helm_params["tolerations"] == [
        {
            "effect": "NoSchedule",
            "key": "platform.neuromation.io/job",
            "operator": "Exists",
        },
        {
            "effect": "NoExecute",
            "key": "node.kubernetes.io/not-ready",
            "operator": "Exists",
            "tolerationSeconds": 300,
        },
        {
            "effect": "NoExecute",
            "key": "node.kubernetes.io/unreachable",
            "operator": "Exists",
            "tolerationSeconds": 300,
        },
    ]
    assert "HUGGING_FACE_HUB_TOKEN" in helm_params["env"]
    assert helm_params["env"]["HUGGING_FACE_HUB_TOKEN"] == {
        "valueFrom": {"secretKeyRef": {"name": "apps-secrets", "key": "hf_token"}}
    }


async def test_values_llm_generation_gpu_4x(setup_clients, mock_get_preset_gpu):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-large"),  # triggers nvidia_gpu=4 in conftest
            ingress_http=IngressHttp(auth=ApoloAuth()),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key="hf_token")
                ),
            ),
            server_extra_args=["--foo"],
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    # Make sure --tensor-parallel-size=4
    assert helm_params["serverExtraArgs"] == ["--foo", "--tensor-parallel-size=4"]


async def test_values_llm_generation_gpu_8x(setup_clients, mock_get_preset_gpu):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-xlarge"),  # triggers nvidia_gpu=8 in conftest
            ingress_http=IngressHttp(auth=ApoloAuth()),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key="hf_token")
                ),
            ),
            server_extra_args=["--bar"],
        ),
        apolo_client=apolo_client,
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    # Make sure --tensor-parallel-size=8
    assert helm_params["serverExtraArgs"] == ["--bar", "--tensor-parallel-size=8"]


async def test_values_llm_generation_gpu_8x_pps(setup_clients, mock_get_preset_gpu):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-xlarge"),  # triggers nvidia_gpu=8 in conftest
            ingress_http=IngressHttp(auth=ApoloAuth()),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key="hf_token")
                ),
            ),
            server_extra_args=["--bar", "--pipeline-parallel-size=8"],
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    assert helm_params["serverExtraArgs"] == ["--bar", "--pipeline-parallel-size=8"]


async def test_values_llm_generation_gpu_8x_pps_and_tps(
    setup_clients,
    mock_get_preset_gpu,
):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-xlarge"),  # triggers nvidia_gpu=8 in conftest
            ingress_http=IngressHttp(auth=ApoloAuth()),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key="hf_token")
                ),
            ),
            server_extra_args=[
                "--bar",
                "--pipeline-parallel-size=8",
                "--tensor-parallel-size=8",
            ],
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )
    assert helm_params["serverExtraArgs"] == [
        "--bar",
        "--pipeline-parallel-size=8",
        "--tensor-parallel-size=8",
    ]


async def test_values_llm_generation__storage_integrated(
    setup_clients, mock_get_preset_gpu
):
    hf_token = "test3"
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(
                name="gpu-small",
            ),
            ingress_http=IngressHttp(
                auth=ApoloAuth(),
            ),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key=hf_token)
                ),
                files_path=ApoloFilesPath(
                    path="storage://some-cluster/some-org/some-proj/some-folder"
                ),
            ),
        ),
        apolo_client=apolo_client,
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    assert helm_params == {
        "serverExtraArgs": [],
        "model": {"modelHFName": "test", "tokenizerHFName": ""},
        "llm": {"modelHFName": "test", "tokenizerHFName": ""},
        "env": {
            "HUGGING_FACE_HUB_TOKEN": {
                "valueFrom": {"secretKeyRef": {"name": "apps-secrets", "key": hf_token}}
            }
        },
        "preset_name": "gpu-small",
        "resources": {
            "requests": {"cpu": "2000.0m", "memory": "0M", "nvidia.com/gpu": "1"},
            "limits": {"cpu": "2000.0m", "memory": "0M", "nvidia.com/gpu": "1"},
        },
        "tolerations": [
            {
                "effect": "NoSchedule",
                "key": "platform.neuromation.io/job",
                "operator": "Exists",
            },
            {
                "effect": "NoExecute",
                "key": "node.kubernetes.io/not-ready",
                "operator": "Exists",
                "tolerationSeconds": 300,
            },
            {
                "effect": "NoExecute",
                "key": "node.kubernetes.io/unreachable",
                "operator": "Exists",
                "tolerationSeconds": 300,
            },
            {"effect": "NoSchedule", "key": "nvidia.com/gpu", "operator": "Exists"},
        ],
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {
                            "matchExpressions": [
                                {
                                    "key": "platform.neuromation.io/nodepool",
                                    "operator": "In",
                                    "values": ["gpu_pool"],
                                }
                            ]
                        }
                    ]
                }
            }
        },
        "ingress": {
            "enabled": True,
            "grpc": {"enabled": False},
            "annotations": {
                "traefik.ingress.kubernetes.io/router.middlewares": (
                    "platform-platform-control-plane-ingress-auth@kubernetescrd,"
                    "platform-platform-control-plane-token-filter@kubernetescrd"
                )
            },
            "className": "traefik",
            "hosts": [
                {
                    "host": f"{AppType.LLMInference.value}--"
                    f"{APP_ID}.apps.some.org.neu.ro",
                    "paths": [{"path": "/", "pathType": "Prefix", "portName": "http"}],
                }
            ],
        },
        "podAnnotations": {
            APOLO_STORAGE_LABEL: '[{"storage_uri": "storage://some-cluster/some-org/some-proj/some-folder", "mount_path": "/root/.cache/huggingface", "mount_mode": "rw"}]'  # noqa: E501
        },
        "podExtraLabels": {
            APOLO_STORAGE_LABEL: "true",
            APOLO_ORG_LABEL: "test-org",
            APOLO_PROJECT_LABEL: "test-project",
        },
        "modelDownload": {"hookEnabled": True, "initEnabled": False},
        "cache": {"enabled": False},
        "nvidiaImage": {
            "pullPolicy": "IfNotPresent",
            "repository": "vllm/vllm-openai",
            "tag": "v0.26.0",
        },
        "gpuProvider": "nvidia",
        "podLabels": {
            "platform.apolo.us/component": "app",
            "platform.apolo.us/preset": "gpu-small",
        },
        "apolo_app_id": APP_ID,
        "envNvidia": {
            "PATH": "/usr/local/cuda/bin:/usr/local/sbin:"
            "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$(PATH)",
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:"
            "/usr/local/nvidia/lib64:$(LD_LIBRARY_PATH)",
        },
    }


async def test_values_llm_generation__autoscaling(setup_clients, mock_get_preset_gpu):
    hf_token = "test3"
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(
                name="gpu-small",
            ),
            ingress_http=IngressHttp(
                auth=ApoloAuth(),
            ),
            hugging_face_model=HuggingFaceModelDetailDynamic(
                id="test",
                name="test",
                visibility="public",
                hf_token=HuggingFaceToken(
                    token_name="token1", token=ApoloSecret(key=hf_token)
                ),
                files_path=ApoloFilesPath(
                    path="storage://some-cluster/some-org/some-proj/some-folder"
                ),
            ),
            http_autoscaling=AutoscalingKedaHTTP(
                scaledown_period=400,
                min_replicas=1,
                max_replicas=2,
                request_rate=RequestRateConfig(
                    granularity=1, target_value=2, window_size=1
                ),
            ),
        ),
        apolo_client=apolo_client,
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    assert helm_params["autoscaling"] == {
        "enabled": True,
        "replicas": {"max": 2, "min": 1},
        "requestRate": {"granularity": "1s", "targetValue": 2, "window": "1s"},
        "scaledownPeriod": 400,
        "externalKedaHttpProxyService": KEDA_HTTP_PROXY_SERVICE,
    }


async def test_values_llm_generation_with_dynamic_model(
    setup_clients, mock_get_preset_gpu
):
    """Test values generation with HuggingFaceModelDetailDynamic input."""
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    # Create a HuggingFaceModelDetailDynamic instance
    dynamic_model = HuggingFaceModelDetailDynamic(
        id="meta-llama/Llama-2-7b-hf",
        name="Llama 2 7B",
        visibility="public",
        files_path=ApoloFilesPath(
            path="storage://some-cluster/some-org/some-proj/cache"
        ),
    )

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-small"),
            ingress_http=IngressHttp(),
            hugging_face_model=dynamic_model,
            tokenizer_hf_name="meta-llama/Llama-2-7b-hf",
            server_extra_args=["--max-model-len=4096"],
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    # Verify model name is extracted from dynamic model's id field
    assert helm_params["model"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"
    assert helm_params["llm"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"

    # Verify cache is configured from files_path
    assert helm_params["modelDownload"]["hookEnabled"] is True
    assert helm_params["modelDownload"]["initEnabled"] is False
    assert helm_params["cache"]["enabled"] is False

    # Verify storage integration labels are set
    assert APOLO_STORAGE_LABEL in helm_params["podExtraLabels"]

    # Verify HF token is empty string (dynamic model doesn't have token)
    assert helm_params["env"]["HUGGING_FACE_HUB_TOKEN"] == ""


async def test_values_llm_generation_with_dynamic_model_no_cache(
    setup_clients, mock_get_preset_gpu
):
    """Test values generation with HuggingFaceModelDetailDynamic without cache."""
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    # Create a HuggingFaceModelDetailDynamic without files_path (no cache)
    dynamic_model = HuggingFaceModelDetailDynamic(
        id="meta-llama/Llama-2-7b-hf",
        name="Llama 2 7B",
        visibility="public",
    )

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-small"),
            ingress_http=IngressHttp(),
            hugging_face_model=dynamic_model,
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    # Verify model name is extracted correctly
    assert helm_params["model"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"

    # Without cache, init container should be used
    assert helm_params["modelDownload"]["hookEnabled"] is False
    assert helm_params["modelDownload"]["initEnabled"] is True
    assert helm_params["cache"]["enabled"] is True

    # No storage integration labels without cache
    assert helm_params["podExtraLabels"] == {}


async def test_values_llm_generation_with_cached_dynamic_model(
    setup_clients, mock_get_preset_gpu
):
    """Test values generation with HuggingFaceModelDetailDynamic
    when model is already cached.

    When cached=True and files_path is set, no download should happen - the model
    files are already on the storage mount.
    """
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    # Create a HuggingFaceModelDetailDynamic with cached=True
    dynamic_model = HuggingFaceModelDetailDynamic(
        id="meta-llama/Llama-2-7b-hf",
        name="Llama 2 7B",
        visibility="public",
        cached=True,  # Model is already cached
        files_path=ApoloFilesPath(
            path="storage://some-cluster/some-org/some-proj/cache"
        ),
    )

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-small"),
            ingress_http=IngressHttp(),
            hugging_face_model=dynamic_model,
            tokenizer_hf_name="meta-llama/Llama-2-7b-hf",
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    # Verify model name is extracted correctly
    assert helm_params["model"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"
    assert helm_params["llm"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"

    # Model is already cached - NO download should happen
    assert helm_params["modelDownload"]["hookEnabled"] is False
    assert helm_params["modelDownload"]["initEnabled"] is False
    assert helm_params["cache"]["enabled"] is False

    # Storage integration should still be configured for mounting the cached model
    assert APOLO_STORAGE_LABEL in helm_params["podExtraLabels"]
    assert APOLO_STORAGE_LABEL in helm_params["podAnnotations"]


async def test_values_llm_generation_with_hf_model_no_cache_no_token(
    setup_clients, mock_get_preset_gpu
):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-small"),
            ingress_http=IngressHttp(),
            hugging_face_model=HuggingFaceModel(
                model_hf_name="meta-llama/Llama-2-7b-hf",
            ),
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    assert helm_params["model"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"
    assert helm_params["modelDownload"]["hookEnabled"] is False
    assert helm_params["modelDownload"]["initEnabled"] is True
    assert helm_params["cache"]["enabled"] is True

    # No storage integration labels without cache
    assert helm_params["podExtraLabels"] == {}


async def test_values_llm_generation_with_hf_model_no_cache_token(
    setup_clients, mock_get_preset_gpu
):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    dynamic_model = HuggingFaceModel(
        model_hf_name="meta-llama/Llama-2-7b-hf",
        hf_token=HuggingFaceToken(
            token_name="mytoken",
            token=ApoloSecret(
                key="sec",
            ),
        ),
    )

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-small"),
            ingress_http=IngressHttp(),
            hugging_face_model=dynamic_model,
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    # Verify model name is extracted correctly
    assert helm_params["model"]["modelHFName"] == "meta-llama/Llama-2-7b-hf"

    # Without cache, init container should be used
    assert helm_params["modelDownload"]["hookEnabled"] is False
    assert helm_params["modelDownload"]["initEnabled"] is True
    assert helm_params["cache"]["enabled"] is True

    # No storage integration labels without cache
    assert helm_params["podExtraLabels"] == {}


async def test_values_llm_generation_with_hf_model_cache_token(
    setup_clients, mock_get_preset_gpu
):
    apolo_client = setup_clients
    input_processor = VLLMInferenceInputsProcessor(client=apolo_client)

    model = HuggingFaceModel(
        model_hf_name="meta-llama/Llama-2-7b-hf",
        hf_token=HuggingFaceToken(
            token_name="mytoken",
            token=ApoloSecret(
                key="sec",
            ),
        ),
        hf_cache=HuggingFaceCache(
            files_path=ApoloFilesPath(
                path="storage://some-cluster/some-org/some-proj/tmp",
            ),
        ),
    )

    helm_params = await input_processor.gen_extra_values(
        input_=VLLMInferenceInputs(
            preset=Preset(name="gpu-small"),
            ingress_http=IngressHttp(),
            hugging_face_model=model,
        ),
        app_type=AppType.LLMInference,
        app_name="llm",
        namespace=DEFAULT_NAMESPACE,
        app_secrets_name=APP_SECRETS_NAME,
        app_id=APP_ID,
    )

    assert helm_params == {
        "serverExtraArgs": [],
        "model": {"modelHFName": "meta-llama/Llama-2-7b-hf", "tokenizerHFName": ""},
        "llm": {"modelHFName": "meta-llama/Llama-2-7b-hf", "tokenizerHFName": ""},
        "env": {
            "HUGGING_FACE_HUB_TOKEN": {
                "valueFrom": {"secretKeyRef": {"name": "apps-secrets", "key": "sec"}}
            }
        },
        "envNvidia": {
            "PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$(PATH)",  # noqa: E501
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib64:$(LD_LIBRARY_PATH)",  # noqa: E501
        },
        "preset_name": "gpu-small",
        "resources": {
            "requests": {"cpu": "2000.0m", "memory": "0M", "nvidia.com/gpu": "1"},
            "limits": {"cpu": "2000.0m", "memory": "0M", "nvidia.com/gpu": "1"},
        },
        "tolerations": [
            {
                "effect": "NoSchedule",
                "key": "platform.neuromation.io/job",
                "operator": "Exists",
            },
            {
                "effect": "NoExecute",
                "key": "node.kubernetes.io/not-ready",
                "operator": "Exists",
                "tolerationSeconds": 300,
            },
            {
                "effect": "NoExecute",
                "key": "node.kubernetes.io/unreachable",
                "operator": "Exists",
                "tolerationSeconds": 300,
            },
            {"effect": "NoSchedule", "key": "nvidia.com/gpu", "operator": "Exists"},
        ],
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {
                            "matchExpressions": [
                                {
                                    "key": "platform.neuromation.io/nodepool",
                                    "operator": "In",
                                    "values": ["gpu_pool"],
                                }
                            ]
                        }
                    ]
                }
            }
        },
        "podLabels": {
            "platform.apolo.us/component": "app",
            "platform.apolo.us/preset": "gpu-small",
        },
        "ingress": {
            "enabled": True,
            "className": "traefik",
            "hosts": [
                {
                    "host": "llm-inference--b1aeaf654526474ba22480d00e5b0109.apps.some.org.neu.ro",  # noqa: E501
                    "paths": [{"path": "/", "pathType": "Prefix", "portName": "http"}],
                }
            ],
            "annotations": {
                "traefik.ingress.kubernetes.io/router.middlewares": "platform-platform-control-plane-ingress-auth@kubernetescrd,platform-platform-control-plane-token-filter@kubernetescrd"  # noqa: E501
            },
            "grpc": {"enabled": False},
        },
        "apolo_app_id": "b1aeaf654526474ba22480d00e5b0109",
        "podAnnotations": {
            "platform.apolo.us/inject-storage": '[{"storage_uri": "storage://some-cluster/some-org/some-proj/tmp", "mount_path": "/root/.cache/huggingface", "mount_mode": "rw"}]'  # noqa: E501
        },
        "podExtraLabels": {
            "platform.apolo.us/inject-storage": "true",
            "platform.apolo.us/org": "test-org",
            "platform.apolo.us/project": "test-project",
        },
        "modelDownload": {"hookEnabled": False, "initEnabled": True},
        "cache": {"enabled": False},
        "gpuProvider": "nvidia",
        "nvidiaImage": {
            "repository": "vllm/vllm-openai",
            "tag": "v0.26.0",
            "pullPolicy": "IfNotPresent",
        },
    }
