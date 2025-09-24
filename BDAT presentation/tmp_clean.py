with open("tables_dirty.txt") as f:
    with open("tables.csv", 'w') as w:
        is_in_table = False
        for line in f:
            if line.startswith("```"):
                is_in_table = not is_in_table
                if not is_in_table:
                    w.write("\n")
                continue

            if is_in_table:
                values = line.split("*")
                values = ["\"" + value.strip() + "\"" for value in values]
                w.write(",".join(values) + "\n")