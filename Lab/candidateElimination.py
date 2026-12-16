import numpy as np
import pandas as pd

data = pd.read_csv('./data/training_data_finds.csv')
concepts = np.array(data.iloc[:, 0:-1])
target = np.array(data.iloc[:, -1])


def learn(concepts, target):
    specific_h = concepts[0].copy()
    print("initialization of specific_h \n", specific_h)

    num_attr = len(specific_h)
    general_h = [["?" for _ in range(num_attr)] for _ in range(num_attr)]
    print("initialization of general_h \n", general_h)

    for i, h in enumerate(concepts):
        t = str(target[i]).strip().lower()

        if t == "yes":
            print(f"Step {i + 1}: Positive instance")
            for x in range(num_attr):
                if h[x] != specific_h[x]:
                    specific_h[x] = '?'
                    if x < len(general_h):
                        general_h[x][x] = '?'

        elif t == "no":
            print(f"Step {i + 1}: Negative instance")
            for x in range(num_attr):
                if h[x] != specific_h[x]:
                    if x < len(general_h):
                        general_h[x][x] = specific_h[x]
                else:
                    if x < len(general_h):
                        general_h[x][x] = '?'

        print(f"Specific hypothesis: {specific_h}")
        print(f"General hypothesis: {general_h}")
        print("\n" + "=" * 30 + "\n")

        # Bo'sh qatorlarni xavfsiz tozalash
        empty_g = ["?"] * num_attr
        general_h = [g for g in general_h if g != empty_g]

    return specific_h, general_h


s_final, g_final = learn(concepts, target)
print("Final Specific_h:", s_final, sep="\n")
print("Final General_h:", g_final, sep="\n")