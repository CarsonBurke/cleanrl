"""Matched pair MLP with its random initialization held fixed."""

from .relation import Relation


def make_agent():
    agent = Relation()
    for module in (agent.key, agent.query, agent.combine):
        module.requires_grad_(False)
    agent.bias.requires_grad_(False)
    return agent
