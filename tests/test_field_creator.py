from heatedchannelrom.field_function_creator import F_creator
import time

t0 = time.time()

F = F_creator()

t1 = time.time()

calculated_vector = F(0.4, 1.2, 0.7)

t2 = time.time()

print(f"Time to create F: {t1 - t0:.6f} s")
print(f"Time to evaluate F: {t2 - t1:.6f} s")
print(f"Total time: {t2 - t0:.6f} s")
