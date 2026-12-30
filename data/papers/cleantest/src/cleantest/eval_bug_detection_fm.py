import subprocess
import argparse
import os
import re
import glob
from pathlib import Path
from subprocess import run
import tarfile
import json
import pandas as pd
import numpy as np
import shutil
import logging

"""
1. 解压包含用evosuite生成的测试样例的压缩包
2. 在解压后的文件夹中，找到测试样例的位置，并用大模型生成的test case代替evosuite生成的测试样例
3. 采用压缩命令，将新的文件夹压缩，并用defects4j命令计算coverage rate
"""

def get_context(java_file):
    contexts = []
    with open(java_file) as f:
        for line in f:
            line = line.strip()
            contexts += [line]
            if line.startswith('@Test'):
                break
    return contexts

def read_json(file_dir):
    with open(file_dir) as f:
        data = json.load(f)
    return data

def read_txt(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError as e:
        print(f"Error reading file with encoding: {e}")
        content = ' '
    return content

def extacts_failing_test_number(input_string):
    lines = input_string.split('\n')
    buggy_pattern = r"Found (\d+) failing tests on buggy version"
    fixed_pattern = r"Found (\d+) failing tests on fixed version"
    failing_test_number_buggy, failing_test_number_fixed = 0,0
    for line in lines:
        buggy_match = re.search(buggy_pattern, line)
        fixed_match = re.search(fixed_pattern, line)
        if buggy_match:
            failing_test_number_buggy = int(buggy_match.group(1))  # Return the number as an integer
        if fixed_match:
            failing_test_number_fixed = int(fixed_match.group(1))
    return failing_test_number_buggy, failing_test_number_fixed


def main():
    parser = argparse.ArgumentParser()
    ## Required parameters
    parser.add_argument("--input_file", default="../result/greedy/d4j_fm_codegpt_all_greedy_processed.csv", type=str, required=True,
                        help="The input data file (a csv file).")
    parser.add_argument("--log_file", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--output_file", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    args = parser.parse_args()

    generated_df = pd.read_csv(args.input_file)
    data = generated_df.to_dict("records")
    #data = data[:3]
    # the dir of evosuite projects including {project_id}-{bug_id}b-{test_generator}.{bug_id}.tar.bz2 of all d4j projects 
    all_projects_dir = os.environ["D4J_TESTS_BUGGY"]  # DDB: configurable absolute path (os.chdir breaks relative ones)
    fixed_project_dir = os.environ["D4J_DEFECT_TEST"]  # DDB: configurable absolute path
    # the dir of new Archive
    aggregate_dir = os.environ["WORK_AGG"] + "/aggretated_d4j_tests"  # DDB: configurable per-shard work dir
    fixed_aggregate_dir = os.environ["WORK_AGG"] + "/fixed_aggretated_d4j_tests"  # DDB: configurable per-shard work dir
    generator='evosuite'

    all_num_bug, num_pass, num_bug_detection, buggy_fail, fixed_fail = 0, 0, 0, True, True
    num_fp, num_tn, num_tp, num_fn, all_num_fail = 0, 0, 0, 0, 0
    all_failing_test_buggy, all_failing_test_fixed = 0,0

    for item_target in data:
        try:
            generate_test_case = item_target['processed_target_generated']
            project = item_target['project_id']
            bug = int(float(item_target['bug_id']))  # DDB: normalize bug_id to int
            all_num_bug += 1
            print("#"*30)
            print(project, bug, flush=True)
            test_tar_dir = f'{all_projects_dir}/{project}/{generator}/{bug}/{project}-{bug}b-{generator}.{bug}.tar.bz2'
            tmp_test_tar_dir = f'{fixed_project_dir}/{project}/{generator}/{bug}/{project}-{bug}f-{generator}.{bug}.tar.bz2'
            if (not os.path.exists(test_tar_dir)) or (not os.path.exists(tmp_test_tar_dir)):
                print(test_tar_dir, flush=True)
                continue
            tar = tarfile.open(test_tar_dir, "r:bz2")
            output = f'{aggregate_dir}/{project}/{generator}/{bug}/'
            if not os.path.exists(output):
                os.makedirs(output)
            tar.extractall(output)
            tar.close()
            
            # 读取evosuite工具生成的测试代码压缩包，将利用LLM生成的测试代码替换evosuite工具生成的测试代码
            os.chdir(output)
            test_file = str(list(Path('.').rglob('*ESTest.java'))[0])
            fold_name = test_file.split("/")[0]
            ori_test_dir = f'{aggregate_dir}/{project}/{generator}/{bug}/{test_file}'
            with open(ori_test_dir) as f:
                content = f.read()
            contents = content.split("\n")
            content_lines = []
            for i in contents:
                if '@Test(timeout = 4000)' in i:
                    break
                else:
                    i = str(i)
                    content_lines.append(i)
            tmp_content = content_lines
            generate_test_case = str(generate_test_case)
            tmp_content.append(generate_test_case)
            tmp_content.append('}')
            final_test = '\n'.join(tmp_content)   # the test case generated from the LLM
            #print("#"*30)
            #print(final_test)
            #print("*"*30)
        
            # 将修改后的test文件压缩为tar.bz2 形式
            output_file = f"{aggregate_dir}/{project}/{generator}/{bug}/{fold_name}"
            compressed_filename = f'{aggregate_dir}/{project}/{generator}/{bug}/{project}-{bug}b-{generator}.{bug}.tar.bz2'
            with open(ori_test_dir, "w") as java_file:
                java_file.write(final_test)
            with tarfile.open(compressed_filename, "w:bz2") as tar:
                tar.add(output_file, arcname=os.path.basename(output_file))
            
            # 如果运行多次，当输出文件中存在已有数据，测试不会被执行，因此需要删除以往数据
            # e.g., ../test_generation/bug_detection/Chart/1
            result_output = os.environ["WORK_AGG"] + f"/bug_detection/{project}/{bug}"  # DDB: configurable per-shard path
            if os.path.exists(result_output):
                shutil.rmtree(result_output)
            
            cmd = f'{os.environ["D4J_HOME"]}/framework/bin/run_bug_detection.pl -p {project} -d {aggregate_dir}/{project}/{generator}/{bug} -o {result_output} -v {bug}b -t {os.environ["WORK_AGG"]}/evo_tmp'  # DDB: configurable D4J_HOME and per-shard tmp
            #logging.info(f'running ({i}/{tot}):', cmd)
            res = subprocess.run(cmd.split(), capture_output=True, timeout=60)
            stdout = res.stdout.decode('utf-8')
            stderr = res.stderr.decode('utf-8')
            num_ok = stderr.count('.OK')
            num_fail = stderr.count('FAIL')
            
            if 'FAIL' in stdout or 'FAIL' in stderr:
                print("have bug true in the buggy version...", flush=True)
                buggy_fail=True
            else:
                print("have bug false in the buggy version....", flush=True)
                buggy_fail = False
                num_pass += 1
        
            #num_fail = stderr.count('FAIL')
            
            # 删除输出的临时文件 
            pattern = f'{os.environ["WORK_AGG"]}/evo_tmp/run_bug_detection.pl_*'  # DDB: clean only this shard's tmp dir
            item = glob.glob(pattern)
            for item in glob.glob(pattern):
                if os.path.isdir(item):
                    shutil.rmtree(item)  # 删除包含内容的文件夹
            
            # 利用test执行后产生的日志信息判断是否能够检测出bug
            output_log_dir = f'{result_output}/bug_detection_log/{project}/run_bug_detection.pl.log'  # DDB: match absolute result_output
            log_content = read_txt(output_log_dir)
            failing_test_number_buggy, failing_test_number_fixed = extacts_failing_test_number(log_content)
            all_failing_test_buggy += failing_test_number_buggy
            all_failing_test_fixed += failing_test_number_fixed
            print("Number of failing test in buggy version: ", failing_test_number_buggy, flush=True)
            print("Number of failing test in fixed version: ", failing_test_number_fixed, flush=True)
            print("&"*30, flush=True)
        except Exception as e:
            print("Exception:", e, flush=True)
        
    print('all_num_focals: ', all_num_bug, 'all_num_pass: ', num_pass, 'num_bug_detection in buggy version: ', all_failing_test_buggy, 'num_bug_detection in fixed version: ', all_failing_test_fixed, flush=True)

if __name__ == '__main__':
    main()

