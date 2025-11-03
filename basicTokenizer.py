
class BasicTokenizer:
    def __init__(self):
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}
        pass

    def train(self, text, vocab_size, verbose=False):
        tokens = text.encode('utf-8')
        tokens = list(tokens) # Without using map(int, ) here, because list() has the function

        ids = list(tokens)
 
        if(vocab_size>256):
            num_merges = vocab_size - 256
        
        for i in range(num_merges):
            stats = self.get_stats(ids)
            current_max_pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = self.merge(ids, current_max_pair, idx)
            self.merges[current_max_pair] = idx

            p0, p1 = current_max_pair[0], current_max_pair[1] 
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

        print("Training finished! Trained by "
              f"text with length:{len(tokens)}")
        print(f"Vocab length:{len(self.vocab)}")
        
        
        return ids, self.vocab


    def encode(self, text):
        merges = self.merges
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = self.get_stats(tokens)
            pair = min(stats, key=lambda p: merges.get(p, float("inf")))
            if pair not in merges:
                break
            idx = merges[pair]
            tokens = self.merge(tokens, pair, idx)
        return tokens

    def decode(self, ids):
        vocab = self.vocab
        tokens = b"".join(vocab[idx] for idx in ids)
        text = tokens.decode("utf-8", errors="replace")

    def get_stats(self, ids):
        '''
        input a list of number tokens, count the occur times of every pair 
        return {(pair) : times}  
        '''
        stats = {}
        pairs = zip(ids, ids[1:])
        
        for pair in pairs:
            stats[pair] = stats.get(pair, 0)+1

        return stats

    def merge(self, ids, pair, idx):
        newids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                newids.append(idx)
                i += 2
            else:
                newids.append(ids[i])
                i += 1
        return newids


if __name__ == '__main__':
    basicToken = BasicTokenizer()
    with open(r'taylorswift.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    ids, vocab = basicToken.train(text, 400)


