"""Remove the option to wait at evaluation, holding the fitted model fixed."""

from .counterfactual import make_agent as build


def remove_premium(module, inputs, output):
    return output.new_full(output.shape, -100.)


def make_agent():
    agent = build()

    def during_evaluation(module, inputs, output):
        if agent.learning:
            return output
        return remove_premium(module, inputs, output)

    agent.option.register_forward_hook(during_evaluation)
    return agent
