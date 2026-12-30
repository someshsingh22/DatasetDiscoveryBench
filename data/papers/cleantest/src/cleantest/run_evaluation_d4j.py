import subprocess
import argparse
import os
import glob
from pathlib import Path
from subprocess import run
import tarfile
import json
import pandas as pd
import numpy as np
import shutil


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


"""
1. 解压包含用evosuite生成的测试样例的压缩包
2. 在解压后的文件夹中，找到测试样例的位置，并用大模型生成的test case代替evosuite生成的测试样例
3. 采用压缩命令，将新的文件夹压缩，并用defects4j命令计算coverage rate
"""
def main():
    parser = argparse.ArgumentParser()

    ## Required parameters
    parser.add_argument("--input_file", default="./test_generation/quality_result/greedy/d4j_fm_codegpt_all_greedy_processed.csv", type=str, required=True,
                        help="The input data file (a csv file).")
    parser.add_argument("--log_file", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--output_file", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    args = parser.parse_args()

    all_num_bug, num_pass, all_num_fail, all_line_ratio, all_branch_ratio, syn_err, comp_err = 0, 0, 0, 0, 0, 0, 0
    examples, err_log = [], []

    # 利用LLM生成的test_case文件，将其转为字典形式存储
    cot_generated_test_dir = args.input_file
    generated_df = pd.read_csv(cot_generated_test_dir)
    data = generated_df.to_dict("records")
    # the dir of evosuite projects including {project_id}-{bug_id}b-{test_generator}.{bug_id}.tar.bz2 of all d4j projects 
    all_projects_dir = os.environ["D4J_TESTS_BUGGY"]  # DDB: configurable absolute path (os.chdir breaks relative ones)
    # the dir of new Archive
    aggregate_dir = os.environ["WORK_AGG"] + "/aggretated_d4j_tests"  # DDB: configurable per-shard work dir
    generator='evosuite'

    for item_target in data:
        try:
            generate_test_case = item_target['processed_target_generated']
            project = item_target['project_id']
            bug = int(float(item_target['bug_id']))  # DDB: normalize bug_id to int
            all_num_bug += 1
            test_tar_dir = f'{all_projects_dir}/{project}/{generator}/{bug}/{project}-{bug}b-{generator}.{bug}.tar.bz2'
            if not os.path.exists(test_tar_dir):
                print(test_tar_dir, flush=True)
                continue
            tar = tarfile.open(test_tar_dir, "r:bz2")
            output = f'{aggregate_dir}/{project}/{generator}/{bug}/'
            if not os.path.exists(output):
                os.makedirs(output)
            tar.extractall(output)
            tar.close()
        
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
            
            output_file = f"{aggregate_dir}/{project}/{generator}/{bug}/{fold_name}"
            compressed_filename = f'{aggregate_dir}/{project}/{generator}/{bug}/{project}-{bug}b-{generator}.{bug}.tar.bz2'
            with open(ori_test_dir, "w") as java_file:
                java_file.write(final_test)
            with tarfile.open(compressed_filename, "w:bz2") as tar:
                tar.add(output_file, arcname=os.path.basename(output_file))
            
            result_output = os.environ["WORK_AGG"] + f"/evo_coverage/{project}/{bug}"  # DDB: configurable per-shard path
            if os.path.exists(result_output):
                shutil.rmtree(result_output)
            #if not os.path.exists(result_output):
            #    os.makedirs(result_output)
            
            cmd = f'{os.environ["D4J_HOME"]}/framework/bin/run_coverage.pl -p {project} -d {aggregate_dir}/{project}/{generator}/{bug} -o {result_output} -v {bug}b -t {os.environ["WORK_AGG"]}/tmp'  # DDB: configurable D4J_HOME and per-shard tmp
            res = subprocess.run(cmd.split(), capture_output=True, timeout=60)
            stdout = res.stdout.decode('utf-8')
            stderr = res.stderr.decode('utf-8')
            num_ok = stderr.count('.OK')
            num_fail = stderr.count('FAIL')
            pattern = f'{os.environ["WORK_AGG"]}/tmp/run_coverage.pl_*'  # DDB: clean only this shard's tmp dir
            #res = subprocess.run(cmd.split(), capture_output=True, timeout=60)
            item = glob.glob(pattern)
            for item in glob.glob(pattern):
                if os.path.isdir(item):
                    shutil.rmtree(item)  # 删除包含内容的文件夹
            if num_fail>0:
                err_log.append(stderr)
                all_num_fail += 1
                ratio_line = 0.0
                ratio_branch = 0.0
            else:
                coverage_dir = f'{result_output}/coverage'
                if not os.path.exists(coverage_dir):
                    continue
                with open(coverage_dir) as f:
                    content = f.read()
                contents = content.split("\n")
                metrics = contents[1].split(",")
                print("metrics:", metrics, flush=True)
                if len(metrics)==1:
                    syn_err += 1
                if len(metrics)>1 and ('-' in contents[1]):
                    comp_err += 1
                if len(metrics)>1 and ('-' not in contents[1]):
                    num_pass += 1
                    project_id = metrics[0]
                    version_id = metrics[1]
                    test_id = metrics[3]
                    lines_total = float(metrics[4])
                    lines_covered = float(metrics[5])
                    branches_total = float(metrics[6])
                    branches_covered = float(metrics[7])
                    ratio_line = lines_covered/lines_total
                    ratio_branch = branches_covered/branches_total
                    all_line_ratio += ratio_line
                    all_branch_ratio += ratio_branch
                    item_target['lines_total'] = lines_total
                    item_target['lines_covered'] = lines_covered
                    item_target['branches_total'] = branches_total
                    item_target['branches_covered'] = branches_covered
                    item_target['ratio_line'] = ratio_line
                    item_target['ratio_branch'] = ratio_branch
                    examples.append(item_target)
        except Exception as e:
            continue
    target_path = args.log_file
    with open(target_path, 'w', encoding='utf-8') as f:
        for item in err_log:
            item = str(item).replace("\n", "")
            f.write("%s\n" % item)

    df = pd.DataFrame(examples)
    df.to_csv(args.output_file, index=False)

    avg_fail_ratio = all_num_fail / all_num_bug if all_num_bug else 0.0  # DDB: guard zero division
    avg_line_ratio = all_line_ratio / num_pass if num_pass else 0.0  # DDB: guard zero division when no test passes
    avg_branch_ratio = all_branch_ratio / num_pass if num_pass else 0.0  # DDB: guard zero division when no test passes
    print('all_num_focals: ', all_num_bug, 'Syntactic error:', syn_err, 'Comp error:', comp_err, 'all_num_pass: ', num_pass, 'avg_line_ratio: ', avg_line_ratio, 'avg_branch_ratio: ', avg_branch_ratio, flush=True)


if __name__ == "__main__":
    main()


