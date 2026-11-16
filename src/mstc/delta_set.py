"""Transactional set deltas; authoritative committed catalogue remains plain sets."""
from collections.abc import MutableSet


class DeltaSet(MutableSet):
    def __init__(self,base):
        self.base=base;self.added=set();self.removed=set()
    def __contains__(self,value):
        return value in self.added or (value not in self.removed and value in self.base)
    def __iter__(self):
        for value in self.base:
            if value not in self.removed:yield value
        yield from self.added
    def __len__(self):return len(self.base)-len(self.removed)+len(self.added)
    def add(self,value):
        if value in self.base:self.removed.discard(value)
        else:self.added.add(value)
    def discard(self,value):
        if value in self.base:self.removed.add(value)
        else:self.added.discard(value)
    def commit_into(self,target):
        target.difference_update(self.removed);target.update(self.added)
        # Keep the exposed prepared state stable even if inspected after commit.
        self.base=target;self.added.clear();self.removed.clear()


def commit_mapping(target,updates):
    for key,value in updates.items():
        if isinstance(value,DeltaSet):value.commit_into(target.setdefault(key,set()))
        else:target[key]=value
