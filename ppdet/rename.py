import os

for root, dirs, files in os.walk("."):
    for file in files:
        if "cpython-38." in file:
            old_path = os.path.join(root, file)
            new_name = file.replace("cpython-38.", "")
            new_path = os.path.join(root, new_name)

            if not os.path.exists(new_path):
                os.rename(old_path, new_path)
                print(f"{old_path} -> {new_path}")
            else:
                print(f"跳过（目标已存在）：{new_path}")