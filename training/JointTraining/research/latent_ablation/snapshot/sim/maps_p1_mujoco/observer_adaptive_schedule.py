"""Plateau-driven batch reduction followed by PyTorch LR reduction."""
import math
import torch


class AdaptiveSchedule:
    def __init__(self, optimizer, config):
        self.config = dict(config)
        c = self.config
        if not (1 <= c['min_batch_size'] <= c['batch_size'] and
                c['batch_patience'] >= 1 and c['lr_patience'] >= 1 and
                0 < c['batch_factor'] < 1 and 0 < c['lr_factor'] < 1 and
                math.isfinite(c['plateau_threshold']) and c['plateau_threshold'] >= 0 and
                0 < c['min_lr'] <= c['lr'] and math.isfinite(c['lr']) and c['save_every'] >= 1):
            raise ValueError('invalid adaptive schedule settings')
        self.batch = c['batch_size']
        self.best = float('inf')
        self.bad = 0
        self.optimizer = optimizer
        # PyTorch reduces when num_bad_epochs > patience, so N-1 means N stale epochs.
        self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=c['lr_factor'], patience=c['lr_patience']-1,
            threshold=c['plateau_threshold'], threshold_mode='abs',
            min_lr=c['min_lr'], eps=0.)

    @property
    def lr(self):
        return self.optimizer.param_groups[0]['lr']

    def step(self, loss):
        if not math.isfinite(loss): raise ValueError('nonfinite validation loss')
        c = self.config
        if self.batch > c['min_batch_size']:
            if loss < self.best - c['plateau_threshold']:
                self.best, self.bad = loss, 0
            else:
                self.bad += 1
            if self.bad >= c['batch_patience']:
                self.batch = max(c['min_batch_size'], min(self.batch-1, int(self.batch*c['batch_factor'])))
                self.bad = 0
                if self.batch == c['min_batch_size']:
                    self.lr_scheduler.best = self.best
                    self.lr_scheduler.num_bad_epochs = 0
                return 'reduce_batch'
        else:
            old = self.lr
            self.lr_scheduler.step(loss)
            if self.lr < old: return 'reduce_lr'
        return 'none'

    def state_dict(self):
        return dict(batch=self.batch, best=self.best, bad=self.bad,
                    lr_scheduler=self.lr_scheduler.state_dict())

    def load_state_dict(self, state):
        self.batch, self.best, self.bad = state['batch'], state['best'], state['bad']
        self.lr_scheduler.load_state_dict(state['lr_scheduler'])
