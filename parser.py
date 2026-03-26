import sys
import math
from collections import defaultdict

class Item:
    def __init__(self, lhs, rhs, dot, start, prob):
        self.lhs = lhs
        self.rhs = rhs
        self.dot = dot
        self.start = start
        self.prob = prob  # Total weight of the best derivation so far

    def next_symbol(self):
        return self.rhs[self.dot] if self.dot < len(self.rhs) else None

    def is_complete(self):
        return self.dot == len(self.rhs)

    def __key(self):
        return (self.lhs, self.rhs, self.dot, self.start)

    def __eq__(self, other):
        return isinstance(other, Item) and self.__key() == other.__key()

    def __hash__(self):
        return hash(self.__key())

class EarleyParser:
    def __init__(self, grammar_file):
        self.grammar = defaultdict(list)
        self.start_symbol = None
        self.load_grammar(grammar_file)

    def load_grammar(self, filename):
        first_lhs = None
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if not parts: continue 
                
                # Fix: Convert the fraction to a Log Probability
                prob = math.log(float(parts[0]))
                
                lhs = parts[1]
                rhs = tuple(parts[2:])
                
                if first_lhs is None:
                    first_lhs = lhs
                    
                self.grammar[lhs].append((rhs, prob))
        
        # JHU files typically use S1. Fallback to S, ROOT, or the very first rule.
        if 'S1' in self.grammar:
            self.start_symbol = 'S1'
        elif 'S' in self.grammar:
            self.start_symbol = 'S'
        elif 'ROOT' in self.grammar:
            self.start_symbol = 'ROOT'
        else:
            self.start_symbol = first_lhs

    def parse(self, sentence):
        words = sentence.split()
        n = len(words)
        chart = [{} for _ in range(n + 1)]
        agendas = [[] for _ in range(n + 1)]

        # Initialize with the detected start symbol
        for rhs, prob in self.grammar.get(self.start_symbol, []):
            initial_item = Item(self.start_symbol, rhs, 0, 0, prob)
            self.add_to_chart(initial_item, 0, chart, agendas)

        for i in range(n + 1):
            while agendas[i]:
                item = agendas[i].pop(0)
                
                if item.is_complete():
                    self.complete(item, i, chart, agendas)
                else:
                    next_s = item.next_symbol()
                    if next_s in self.grammar:
                        self.predict(next_s, i, chart, agendas)
                    else:
                        if i < n:
                            self.scan(item, i, words[i], chart, agendas)
        return chart

    def add_to_chart(self, item, index, chart, agendas):
        """
        Handles O(1) duplicate checks and derivation updates.
        """
        if item in chart[index]:
            # If we found another derivation for an existing item...
            if item.prob > chart[index][item].prob:
                chart[index][item].prob = item.prob
                # Re-add to the agenda so the better probability propagates 
                agendas[index].append(item) 
            return
            
        chart[index][item] = item
        agendas[index].append(item)

    def predict(self, symbol, index, chart, agendas):
        for rhs, prob in self.grammar[symbol]:
            # Base probability of a predicted item is just the rule's probability
            new_item = Item(symbol, rhs, 0, index, prob)
            self.add_to_chart(new_item, index, chart, agendas)

    def scan(self, item, index, word, chart, agendas):
        if item.next_symbol() == word:
            # Word matches, carry the probability forward
            new_item = Item(item.lhs, item.rhs, item.dot + 1, item.start, item.prob)
            self.add_to_chart(new_item, index + 1, chart, agendas)

    def complete(self, item, index, chart, agendas):
        # Add probabilities to get the total weight of the derivation
        for prev_item in list(chart[item.start].values()):
            if prev_item.next_symbol() == item.lhs:
                
                # Fix: Add log probabilities instead of multiplying
                new_prob = prev_item.prob + item.prob 
                
                new_item = Item(prev_item.lhs, prev_item.rhs, prev_item.dot + 1, prev_item.start, new_prob)
                self.add_to_chart(new_item, index, chart, agendas)

    def print_chart(self, chart, sentence):
        words = sentence.split()
        for i, column in enumerate(chart):
            print(f"\n{'='*40}\nChart[{i}]", end="")
            if i > 0:
                print(f" (After scanning: '{words[i-1]}')")
            else:
                print()
            print('='*40)
            
            for item in sorted(column.values(), key=lambda x: (x.start, x.lhs)):
                rhs_list = list(item.rhs)
                rhs_list.insert(item.dot, '•')
                rhs_str = " ".join(rhs_list)
                print(f"{item.lhs:<5} -> {rhs_str:<25} [{item.start}, {i}]  (prob: {item.prob:.6e})")

    def calculate_final_probability(self, chart, sentence):
        """
        Extracts the final successful parses from the chart and returns their probabilities.
        Because our add_to_chart method keeps the 'best derivation', this will return
        the probability of the most likely tree.
        """
        n = len(sentence.split())
        # Look in the very last column of the chart for a complete start_symbol that started at 0
        success_items = [
            item for item in chart[n].values() 
            if item.lhs == self.start_symbol and item.start == 0 and item.is_complete()
        ]
        
        return success_items

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python parse.py <grammar_file> <sentence_file>")
        sys.exit(1)
    
    parser = EarleyParser(sys.argv[1])
    
    with open(sys.argv[2], 'r', encoding='utf-8') as sen_file:
        for line_num, line in enumerate(sen_file, 1):
            sentence = line.strip()
            if not sentence: continue
            
            print(f"\n{'='*50}")
            print(f"Parsing: {sentence}")
            print(f"{'='*50}")
            
            # 1. Generate the Chart
            results = parser.parse(sentence)
            
            # 2. Print the Chart for your report
            parser.print_chart(results, sentence)
            
            # 3. Calculate and print the probability
            final_parses = parser.calculate_final_probability(results, sentence)
            
        print("\n" + "*"*50)
        if final_parses:
            print("PARSE SUCCESSFUL!")
            best_parse = max(final_parses, key=lambda x: x.prob)
            
            # Try to convert the log prob back to a real probability
            try:
                real_prob = math.exp(best_parse.prob)
                print(f"Best Tree Log-Probability: {best_parse.prob:.5f}")
                print(f"Best Tree Real Probability: {real_prob:.5e}")
            except OverflowError:
                print(f"Best Tree Log-Probability: {best_parse.prob:.5f}")
                print("Best Tree Real Probability: 0.0 (Underflowed to 0)")
        else:
            print(f"PARSE FAILED: No complete '{parser.start_symbol}' found spanning the entire sentence.")
        print("*"*50)