from pathlib import Path


def collect_his_files():
    files_list = []
    dir = '/Users/blagojnikolov/Desktop/@tmp/NPP_Py'
    path = Path(dir)

    for items in path.iterdir():
        if items.is_file():
            tmp_name = items.name.split('-', 1)[0]
            if tmp_name == "History": files_list.append(items)
    files_list.sort()
    return files_list


def rw_on_files(file_list: list):
    to_files = '/Users/blagojnikolov/Desktop/@tmp/NPP_Py/allData.csv'
    for item in file_list:
      with open(item, "r") as f:
          content = f.read()
          with open(to_files, "a") as f:
              f.write(content)




fdata = collect_his_files()
rw_on_files(fdata)