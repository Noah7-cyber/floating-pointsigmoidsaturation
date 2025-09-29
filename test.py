import numpy as np

# Check what precisions are available
print("float32:", np.finfo(np.float32))
print("float64:", np.finfo(np.float64))
print("longdouble:", np.finfo(np.longdouble))

# Example: adding a tiny number to a huge one
big = 1e20
small = 1.0

print("\nAdding small to big:")

print("float32:", np.float32(big) + np.float32(small))
print("float64:", np.float64(big) + np.float64(small))
print("longdouble:", np.longdouble(big) + np.longdouble(small))
