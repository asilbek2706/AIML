import csv

with open('./data/training_data_finds.csv', "r", newline="", encoding="utf-8") as file:
    reader = csv.reader(file)
    data = list(reader)

attributes = data[0][:-1]
training_examples = data[1:]
hypothesis = ["0"] * len(attributes)

for exmaple in training_examples:
    inputs = exmaple[:-1]
    target = exmaple[-1].strip().lower()

    if target == "yes":
        for i in range(len(hypothesis)):
            if hypothesis[i] == "0":
                hypothesis[i] = inputs[i]
            elif hypothesis[i] != inputs[i]:
                hypothesis[i] = "?"
        print("Positive examples: ", inputs)
        print("Updated examples: ", hypothesis)

print("===== Final hypothesis =====")
print(dict(zip(attributes, hypothesis)))