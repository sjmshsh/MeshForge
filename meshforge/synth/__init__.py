"""Model-driven synthesis, salvage, physical layout and distribution evaluation.

Heavy model dependencies are optional and loaded only by the selected backend.
"""

from meshforge.synth.agent_l2_surgery import AgentL2Surgery, SiglipFidelity
from meshforge.synth.agent_pcg import AgentPCG, BlenderSandbox, HFChat, OpenAIChat, validate_script
from meshforge.synth.gen3d_bootstrap import BootstrapFunnel, Hunyuan3DGenerator, training_assets
from meshforge.synth.physics_layout import settle, verify_contacts
from meshforge.synth.sim2real import VisionEncoder, cmmd, dinov2_fid, evaluate_tiers, render_tiers

__all__ = [
    "AgentL2Surgery",
    "AgentPCG",
    "BlenderSandbox",
    "BootstrapFunnel",
    "HFChat",
    "Hunyuan3DGenerator",
    "OpenAIChat",
    "SiglipFidelity",
    "VisionEncoder",
    "cmmd",
    "dinov2_fid",
    "evaluate_tiers",
    "render_tiers",
    "settle",
    "training_assets",
    "validate_script",
    "verify_contacts",
]
