class MaxHeap():
    def __init__(self):
        self.heap = []
        self.pos = {}

    def size(self):
        return len(self.heap)

    def update_key(self, item, priority):
        if item not in self.pos:
            idx = len(self.heap)
            self.heap.append([priority, item])
            self.pos[item] = idx
            self._sift_up(idx)
        else:
            idx = self.pos[item]
            old_priority = self.heap[idx][0]
            self.heap[idx][0] = priority
            if priority > old_priority:
                self._sift_up(idx)
            else:
                self._sift_down(idx)

    def pop_max(self):
        assert self.heap

        min_entry = self.heap[0]
        last_entry = self.heap.pop()
        del self.pos[min_entry[1]]

        if self.heap:
            self.heap[0] = last_entry
            self.pos[last_entry[1]] = 0
            self._sift_down(0)
        return tuple(min_entry)
    
    def _swap(self, i, j):
        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]
        self.pos[self.heap[i][1]] = i
        self.pos[self.heap[j][1]] = j
        
    def _sift_up(self, idx):
        while idx > 0:
            parent = (idx - 1) // 2
            if self.heap[idx][0] > self.heap[parent][0]:
                self._swap(idx, parent)
                idx = parent
            else:
                break

    def _sift_down(self, idx):
        while True:
            biggest = idx
            left, right = 2 * idx + 1, 2 * idx + 2
            if left < len(self.heap) and self.heap[left][0] > self.heap[biggest][0]:
                biggest = left
            if right < len(self.heap) and self.heap[right][0] > self.heap[biggest][0]:
                biggest = right
            if idx != biggest:
                self._swap(idx, biggest)
                idx = biggest
            else:
                break
