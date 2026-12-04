"""6.2. Целые числа от 1 до 10 и максимум последовательности."""
import numpy as np
from analysis import integer_sequence

if __name__ == "__main__":
    my_array = integer_sequence()
    print("По тексту задания, от 1 до 10:", my_array)
    print("Максимум:", np.max(my_array))
    print("В иллюстрации np.arange(11) начинается с нуля:", np.arange(11, dtype=int))
