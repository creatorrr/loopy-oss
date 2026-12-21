"""Loopy's fixed-perch, multimodal body-control environment."""

# Gymnasium can load this lazily using gym.make('body_gym:LoopyBody-v0', ...).
try:
    from gymnasium.envs.registration import register
except ModuleNotFoundError as exc:
    if exc.name != "gymnasium":
        raise
else:
    register(id="LoopyBody-v0", entry_point="body_gym.env:BodyGym")
    register(id="LoopyConversation-v0", entry_point="body_gym.conversation_env:ConversationGym")
