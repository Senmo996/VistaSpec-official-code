"""HiViS ReTurn ablation backend pairing C1 turn-aware cropping + C2 position compaction with the MSE-fitted
feature-shift rectifier (68f179, draft_feature_rectifier), isolating the C3 training objective against C1+C2
and multi-depth CE ReTurn while keeping agent_return.py and agent_rectifier.py untouched."""
from .agent_crop import AgentRectifierCropBackend
from .agent_return import AgentReturnBackend


class AgentReturnMseBackend(AgentReturnBackend):
    """HiViS drafter: crop (C1) + compacted positions (C2) + MSE feature rectifier on generated rows."""

    def __init__(self, config):
        if not config.get('draft_position_compaction'):
            raise ValueError('qwen-agent-return-mse requires draft_position_compaction=True')
        spec = config.get('draft_feature_rectifier')
        if not isinstance(spec, dict) or spec.get('scope') != 'generated':
            raise ValueError('qwen-agent-return-mse requires draft_feature_rectifier with scope="generated"')
        if config.get('draft_visual_rectifier') is not None or config.get('draft_rectifier_benchmarks') is not None:
            raise ValueError('qwen-agent-return-mse accepts only draft_feature_rectifier')
        base = {k: v for k, v in config.items() if k != 'draft_position_compaction'}
        AgentRectifierCropBackend.__init__(self, dict(base, backend='qwen-agent-rectifier-crop'))
        self.config.update(backend=config['backend'], draft_position_compaction=True)
        self._vcr = self._gate = self._signals = self._mass = None
