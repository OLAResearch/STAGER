from __future__ import annotations

from pathlib import Path

from stager.rl.reasoning_only_data import (
    EXPECTED_EXCLUDED_WSI_FILENAMES,
    EXPECTED_SOURCE_TRAIN_CASES,
    EXPECTED_TRAIN_CASES,
    initial_prompt,
)

ROOT = Path(__file__).resolve().parents[3]


def test_grpo_reward_uses_final_answer_correctness() -> None:
    from stager.rl.reward import compute_outcome_reward

    for first_action in ("answer", "retrieve", "crop"):
        for correct, expected in ((True, 1.0), (False, 0.0)):
            reward = compute_outcome_reward(
                final_success=correct, first_action_type=first_action
            )
            assert reward["reward_total"] == expected
            assert reward["reward_success_indicator"] == expected
            assert reward["reward_geo"] == 0.0


def test_reasoning_only_train_pool_contract() -> None:
    assert EXPECTED_SOURCE_TRAIN_CASES == 698
    assert EXPECTED_TRAIN_CASES == 693
    assert len(EXPECTED_EXCLUDED_WSI_FILENAMES) == 5
    assert sum(
        name.startswith("GTEX-") for name in EXPECTED_EXCLUDED_WSI_FILENAMES
    ) == 4


def test_initial_prompt_is_exact_reasoning_only_conch_action_space() -> None:
    prompt = initial_prompt(
        "Which diagnosis is most likely?",
        max_steps=20,
        retrieval_encoder_name="conch",
    )
    assert [message["role"] for message in prompt] == ["system", "user"]
    system = prompt[0]["content"]
    assert "CONCH" in system
    assert "PLIP" not in system
    assert "- retrieve:" in system
    assert "- answer:" in system
    assert "- crop:" not in system


def test_reasoning_only_launcher() -> None:
    launcher = (
        ROOT
        / "scripts/train/reasoning-only-grpo/run_reasoning_only_grpo.sh"
    ).read_text()
    assert 'GIANT_RL_ACTOR_UPDATE_MASK_MODE="${GIANT_RL_ACTOR_UPDATE_MASK_MODE:-full_trajectory_full_content}"' in launcher
    assert "+data.apply_chat_template_kwargs.enable_thinking=False" in launcher
    assert 'cmd=("$grpo_python" -m stager.rl.verl_main_ppo' in launcher
    assert 'grpo_python="${STAGER_GRPO_PYTHON:-python}"' in launcher
    assert "activate_roihu" not in launcher
    assert "actor_rollout_ref.model.external_lib=stager.rl.verl_vllm_ref_patch" in launcher
    assert (
        "actor_rollout_ref.rollout.checkpoint_engine.custom_backend_module="
        "stager.rl.verl_memory_patch"
    ) in launcher
    assert "actor_rollout_ref.model.lora_rank=16" in launcher
    assert "actor_rollout_ref.model.path=\"$MODEL_PATH\"" in launcher
    assert "trainer.total_training_steps=\"$TOTAL_TRAINING_STEPS\"" in launcher
    assert "trainer.v1.sampler.sync_refill_failed_groups=True" in launcher
    assert "DEFAULT_GDN_PREFILL_BACKEND=triton" in launcher
    assert "DEFAULT_GDN_PREFILL_BACKEND=flashinfer" in launcher
    assert "engine_kwargs.vllm.gdn_prefill_backend" in launcher
    assert 'PPO_MINI_BATCH_SIZE="$TRAIN_BATCH_SIZE"' in launcher
    assert 'algorithm.rollout_correction.bypass_mode="${ROLLOUT_CORRECTION_BYPASS_MODE:-True}"' in launcher
    assert 'FILTER_GROUPS="${FILTER_GROUPS:-0}"' in launcher
    assert 'REPORT_TO="${REPORT_TO:-none}"' in launcher
    assert 'WANDB_MODE="${WANDB_MODE:-online}"' in launcher
    assert 'WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_NAME}"' in launcher
    assert "TRAINER_LOGGER='[console,wandb]'" in launcher
    assert 'trainer.logger="$TRAINER_LOGGER"' in launcher
    assert "algorithm.filter_groups.enable=" in launcher
    assert "algorithm.filter_groups.metric=reward" in launcher
    assert "algorithm.filter_groups.max_inflight_gen_batches=1" in launcher
    assert 'NUM_GPUS="${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-1}}"' in launcher
    assert 'trainer.n_gpus_per_node="$NUM_GPUS"' in launcher
    assert 'actor_rollout_ref.rollout.agent.num_workers="${AGENT_WORKERS:-4}"' in launcher
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=False" in launcher
    assert "actor_rollout_ref.actor.strategy=fsdp2" in launcher
    assert "actor_rollout_ref.ref.strategy=fsdp2" in launcher
    assert "param_dtype: fp32" in launcher
    assert "reduce_dtype: fp32" in launcher
    assert "GIANT_RL_FSDP2_FP32_PARAMS_BF16_AUTOCAST=1" in launcher
    assert launcher.count("DATALOADER_NUM_WORKERS") >= 6
    assert "data.dataloader_num_workers=" in launcher
    assert 'GIANT_RL_LORA_EXPORT_ROOT="$OUTPUT_DIR/lora_checkpoints"' in launcher
    assert 'GIANT_RL_LORA_BASE_MODEL="$MODEL_PATH"' in launcher
    assert 'MAX_TURN_TOKENS="${MAX_TURN_TOKENS:-4096}"' in launcher
    assert 'MAX_IMAGES_PER_PROMPT="${MAX_IMAGES_PER_PROMPT:-20}"' in launcher
    assert 'MIN_PIXELS="${MIN_PIXELS:-50176}"' in launcher
    assert 'MAX_PIXELS="${MAX_PIXELS:-802816}"' in launcher
    assert '\n"${cmd[@]}"\n' in launcher
    assert 'exec "${cmd[@]}"' not in launcher
