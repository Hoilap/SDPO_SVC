from pathlib import Path

from experiments.continual.lora_group_two_stage import evaluation_command, plans


def test_two_stage_lora_continues_from_merged_math_with_normalized_weights():
    source, root = Path('/source'), Path('/run')
    manifest = dict(base_model='/base', train=dict(math=['m'], science=['s']),
                    validation=dict(math=['vm'], science=['vm', 'vs']))
    stages = plans(source, root, manifest)
    assert [p['stage'] for p in stages] == ['math', 'science']
    assert stages[0]['initial'] == '/base'
    assert stages[1]['initial'] == stages[0]['target'] == '/run/hf_models/01-math-raw'
    for p in stages:
        assert p['command'][2] == 'experiments.continual.lora_sdpo_train'
        cfg = dict(x.split('=', 1) for x in p['command'][5:])
        assert cfg['trainer.total_training_steps'] == '50'
        assert cfg['+trainer.warmup_checkpoint_steps'] == '[50]'
        assert cfg['actor_rollout_ref.model.lora_rank'] == '64'
        assert cfg['actor_rollout_ref.model.lora_alpha'] == '128'
        assert cfg['actor_rollout_ref.actor.self_distillation.teacher_path'] == p['initial']
        assert cfg['actor_rollout_ref.actor.self_distillation.group_reward_gate'] == 'False'
        assert cfg['actor_rollout_ref.actor.self_distillation.group_reward_weighting'] == 'abs_advantage'
        assert cfg['actor_rollout_ref.actor.self_distillation.gradient_mode'] == 'direct'
        assert cfg['actor_rollout_ref.actor.optim.lr_warmup_steps'] == '0'


def test_legacy_evaluator_compatible_cli():
    command = evaluation_command(Path('/source'), Path('/output'), '/base', 'math', ['a', 'b'], True)
    assert '--max-response-length' not in command
    assert command[-1] == '--preflight-only'
    assert command[command.index('--val-files') + 1:command.index('--output-root')] == ['a', 'b']
