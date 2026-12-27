import torch

from semilearn.core.hooks import Hook


class SASTThresholdingHook(Hook):

    def __init__(self, num_classes, base_thresh=0.95, momentum=0.999, per_class=False, *args, **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.per_class = per_class
        self.momentum = momentum
        self.base_thresh = base_thresh

        if not self.per_class:
            self.prob_max_mu_t = torch.tensor(self.base_thresh)
        else:
            self.prob_max_mu_t = torch.ones(self.num_classes) * self.base_thresh

    @torch.no_grad()
    def update(self, probs_x_ulb):

        self.prob_max_mu_t = self.prob_max_mu_t.to(probs_x_ulb.device)

        max_probs = probs_x_ulb.max(dim=-1).values

        if not self.per_class:
            prob_max_mu_batch = torch.mean(max_probs)
            self.prob_max_mu_t = self.momentum * self.prob_max_mu_t + (1 - self.momentum) * prob_max_mu_batch
        return max_probs

    @torch.no_grad()
    def masking(self, algorithm, logits_x_ulb, softmax_x_ulb=True, *args, **kwargs):

        if softmax_x_ulb:
            probs_x_ulb = algorithm.compute_prob(logits_x_ulb.detach())
        else:
            probs_x_ulb = logits_x_ulb.detach()

        max_probs = self.update(probs_x_ulb)
        mu_p = torch.max(self.prob_max_mu_t, torch.tensor(self.base_thresh, device=self.prob_max_mu_t.device))
        return max_probs.ge(mu_p)
