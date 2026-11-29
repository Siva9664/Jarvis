def calculate_average(numbers):
    if len(numbers) == 0:
        return 0.0
    total = sum(numbers)
    return total / len(numbers)

if __name__ == "__main__":
    assert calculate_average([10, 20, 30]) == 20
    empty_avg = calculate_average([])
    assert empty_avg == 0.0
    print("All tests passed successfully!")
