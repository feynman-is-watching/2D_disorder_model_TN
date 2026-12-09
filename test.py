N = 1000281

print("Hello world")

def prime_num(N):
  if N == 1: return False

  for i in range(2, int(N**0.5 + 1)):
    if N % i == 0:
      return False
  return True


print(f"Does {N} is a prime number?", prime_num(N))
