import re

from ari_kbqa.actor.search_in_freebase import convert_to_query
from ari_kbqa.data_preprocess.optimize_golden_relation import (
    decide_relation_sequence,
    find_entity,
    find_name,
    find_relation as find_relation_opt,
)
from ari_kbqa.executor.sparql_executor import execute_query_with_odbc
from ari_kbqa.utils.sparql_execution import (
    get_in_entities_with_odbc,
    get_in_relations_with_odbc,
    get_out_entities_with_odbc,
    get_out_relations_with_odbc,
)


# type=head/tail
def find_relation(entity_id, type):
    relation = []
    if type == "tail":
        relation = get_in_relations_with_odbc(entity_id)
    elif type == "head":
        relation = get_out_relations_with_odbc(entity_id)
    return relation


def extract_relation(logical_form):
    """提取第一跳关系"""
    pattern = r'\[ ([^\]]+) \]'
    matches = re.findall(pattern, logical_form)
    if matches:
        return matches[0]
    return None


def extract_last_relation(logical_form):
    """提取最后一个关系"""
    pattern_1 = r'JOIN\s*\[.*?\]\s*(?:\[[^\]]*\])?|\bJOIN\s*\(.*?\)(?:\s*\[[^\]]*\])?'
    matches = re.findall(pattern_1, logical_form)
    if not matches:
        # 尝试另一种模式
        pattern_1 = r'JOIN\s*\[.*?\]\s*(?:\[[^\]]*\])?|\bJOIN\s*\(.*?\)(?:\s*\[[^\]]*\])?'
        matches = re.findall(pattern_1, logical_form)

    if matches:
        first_match = [match.strip() for match in matches if match.strip()][0]
        pattern_2 = r'\[\s*([^\]]+)\s*\]'
        matches = re.findall(pattern_2, first_match)
        if matches:
            second_match = [match.strip() for match in matches if match.strip()][0]
            return second_match

    # 如果上述方法失败，使用更简单的方法
    pattern = r'\[ ([^\]]+) \]'
    matches = re.findall(pattern, logical_form)
    if matches:
        return matches[0]

    return None


def correct_entity_for_logical_form(entity_map, logical_form):
    """
    修正逻辑形式中的实体格式，直接使用entity_map中的实体替换
    """
    if logical_form.strip() == "[ EOS ]":
        return logical_form

    try:
        # 提取逻辑形式中的实体部分
        logical_form_entity = logical_form.split("[")[-1].split("]")[0].strip()

        # 获取entity_map中的实体名称（通常只有一个）
        entity_name = list(entity_map.values())[0]  # 假设entity_map只有一个键值对

        # 直接替换实体
        corrected_logical_form = logical_form.replace(f"[ {logical_form_entity} ]", f"[ {entity_name} ]")
        return corrected_logical_form

    except Exception as e:
        print(f"实体修正出错: {e}")

    return logical_form


def get_executed_entities(logical_form, entity_map, name_dict):
    """执行逻辑形式获取尾实体，先修正实体格式"""
    try:
        # 首先修正逻辑形式中的实体格式
        corrected_logical_form = correct_entity_for_logical_form(entity_map, logical_form)

        if corrected_logical_form != logical_form:
            print(f"修正实体格式: '{logical_form}' -> '{corrected_logical_form}'")

        # 创建映射
        map_data = {}
        for entity_id, entity_name in entity_map.items():
            map_data[entity_name] = entity_id

        query = convert_to_query(corrected_logical_form, map_data, name_dict)
        answers = list(execute_query_with_odbc(query))

        # 处理URI格式，提取m.xxx格式的ID
        simplified_answers = []
        for answer in answers:
            if answer and isinstance(answer, str):
                if "http://rdf.freebase.com/ns/" in answer:
                    # 从URI中提取实体ID
                    entity_id = answer.replace("http://rdf.freebase.com/ns/", "")
                    simplified_answers.append(entity_id)
                else:
                    # 如果是纯文本名称，尝试在entity_map中查找对应的ID
                    found = False
                    for ent_id, ent_name in entity_map.items():
                        if answer == ent_name:
                            simplified_answers.append(ent_id)
                            found = True
                            break

                    # 如果在entity_map中找不到，尝试在name_dict中查找
                    if not found:
                        for ent_id, names in name_dict.items():
                            if answer in names:
                                simplified_answers.append(ent_id)
                                found = True
                                break

                    # 如果仍然找不到，记录警告并跳过
                    if not found:
                        print(f"警告: 无法找到实体名称 '{answer}' 对应的ID，将被跳过")
            elif answer:  # 如果不是字符串但有值
                simplified_answers.append(str(answer))

        return simplified_answers
    except Exception as e:
        print(f"执行逻辑形式时出错: {e}")
        return []


def get_all_adjacent_relations_for_entities(entities, is_reverse_relation, gold_relation=None, verbose=False):
    """
    获取实体的所有邻接关系，如果指定了gold_relation且在当前方向找不到，则尝试反向查找
    """
    all_relations = set()

    # 确定关系方向
    direction = "入关系" if is_reverse_relation else "出关系"
    if verbose:
        print(f"收集{direction}方向")

    # 根据方向收集关系
    if is_reverse_relation:
        # 收集入关系
        for entity in entities:
            relations = get_in_relations_with_odbc(entity)
            all_relations.update(relations)
    else:
        # 收集出关系
        for entity in entities:
            relations = get_out_relations_with_odbc(entity)
            all_relations.update(relations)

    all_relations_list = list(all_relations)
    if verbose:
        print(f"找到 {len(all_relations_list)} 个邻接关系")
        print(f"邻接关系 {all_relations_list[:5] if len(all_relations_list) > 5 else all_relations_list}")

    # 检查gold_relation是否在候选关系中
    if gold_relation:
        normalized_gold = normalize_relation(gold_relation)
        found = False
        for rel in all_relations_list:
            if normalize_relation(rel) == normalized_gold:
                found = True
                break

        # 如果在当前方向找不到gold_relation，尝试反向查找
        if not found:
            if verbose:
                print(f"在{direction}中找不到金标准关系 {gold_relation}，尝试反向查找")

            # 反向查找
            opposite_relations = set()
            if is_reverse_relation:
                # 尝试出关系
                for entity in entities:
                    relations = get_out_relations_with_odbc(entity)
                    opposite_relations.update(relations)
                if verbose:
                    print(f"尝试出关系方向，找到 {len(opposite_relations)} 个关系")
            else:
                # 尝试入关系
                for entity in entities:
                    relations = get_in_relations_with_odbc(entity)
                    opposite_relations.update(relations)
                if verbose:
                    print(f"尝试入关系方向，找到 {len(opposite_relations)} 个关系")

            # 检查反向关系中是否包含gold_relation
            for rel in opposite_relations:
                if normalize_relation(rel) == normalized_gold:
                    if verbose:
                        print(f"在反向关系中找到了金标准关系 {gold_relation}")
                    # 使用反向查找的结果
                    return list(opposite_relations)

    return all_relations_list


# 辅助函数：标准化关系表示以便比较
def normalize_relation(relation):
    """将关系标准化为统一格式以便比较"""
    if relation is None:
        return None

    # 替换常见分隔符
    normalized = relation.replace(" , ", ".")
    normalized = normalized.replace(", ", ".")
    normalized = normalized.replace(" ", "_")

    # 转为小写
    return normalized.lower()


def process_logical_form(lf):
    """处理逻辑形式，判断是否为 EOS 标记"""
    if lf.strip() == "[ EOS ]":
        return {
            "is_eos": True,
            "logical_form": lf,
            "last_relation": None,
            "is_reverse_relation": False,
            "candidate_relations": []
        }

    # 不是 EOS，继续正常处理
    return {
        "is_eos": False,
        "logical_form": lf
    }


def process_first_hop(lf, head_entity_id, gold_relation=None, verbose=False):
    """处理第一跳逻辑形式"""
    result = process_logical_form(lf)
    if result["is_eos"]:
        return result

    # 检查关系方向
    is_reverse_relation = True
    if "( R [" in lf or "( R[" in lf or "(R [" in lf or "(R[" in lf:
        is_reverse_relation = False
        if verbose:
            print("关系方向: 出关系 (outgoing)")
    elif verbose:
        print("关系方向: 入关系 (incoming)")

    first_relation = extract_relation(lf)
    if verbose:
        print("第一跳关系:", first_relation)

    # 获取第一跳候选关系集，传入金标准关系
    candidates = get_all_adjacent_relations_for_entities(
        [head_entity_id], is_reverse_relation, gold_relation, verbose)

    return {
        "is_eos": False,
        "logical_form": lf,
        "last_relation": first_relation,
        "is_reverse_relation": is_reverse_relation,
        "candidate_relations": candidates
    }

# 反转映射关系，将实体名称映射到实体ID
def reverse_mapping_key_value(data):
    for i in range(len(data)):
        map = {}
        for j in range(len(list(data[i]["map_data"].items()))):
            question_entity_id, question_entity_name = list(data[i]["map_data"].items())[j]
            map[question_entity_name] = question_entity_id
        data[i]["map_data"] = map
    # print(f"Reversed mapping: {data[i]['map_data']}")
    return data


def process_subsequent_hop(lf, previous_hop_tail_entities, gold_relation=None, verbose=False):
    """处理后续跳逻辑形式"""
    # 检查是否为 EOS
    result = process_logical_form(lf)
    if result["is_eos"]:
        return result

    # 提取最外层的JOIN部分
    pattern_outer = r'JOIN\s*(\(.*?\))\s*\('
    outer_match = re.search(pattern_outer, lf)

    is_reverse_relation = True
    if outer_match:
        relation_part = outer_match.group(1)
        if verbose:
            print(f"关系部分:", relation_part)

        # 检查关系部分是否包含 R 标记
        if "R [" in relation_part or "R[" in relation_part:
            is_reverse_relation = False
            if verbose:
                print(f"关系方向: 出关系 (outgoing)")
        elif verbose:
            print(f"关系方向: 入关系 (incoming)")
    else:
        # 如果无法提取，使用简单的方法检查
        if "( R [" in lf or "( R[" in lf or "(R [" in lf or "(R[" in lf:
            is_reverse_relation = False
            if verbose:
                print(f"关系方向: 出关系 (outgoing) - 使用简单检查")
        elif verbose:
            print(f"关系方向: 入关系 (incoming) - 使用简单检查")

    # 提取最后一个关系
    last_relation = extract_last_relation(lf)
    if verbose:
        print(f"最后关系:", last_relation)

    # 获取候选关系集，传入金标准关系以便在需要时尝试反向查找
    candidates = get_all_adjacent_relations_for_entities(
        previous_hop_tail_entities, is_reverse_relation, gold_relation, verbose)

    if verbose:
        print(f"候选关系集: {len(candidates)} 个关系")
        if len(candidates) > 5:
            print("前5个候选关系:", candidates[:5], "...")
        else:
            print("候选关系:", candidates)

    return {
        "is_eos": False,
        "logical_form": lf,
        "last_relation": last_relation,
        "is_reverse_relation": is_reverse_relation,
        "candidate_relations": candidates
    }


def search_relations(relation, head_entity, k, is_reverse_relation=False):
    """根据方向性筛选邻接关系"""
    # 根据方向性选择关系类型
    # if is_reverse_relation:
    #     # 反向关系（R方向）收集入关系
    #     adjacent_relations = find_relation(head_entity, "tail")
    #     print(f"Collecting INCOMING relations direction")
    # else:
    #     # 正向关系收集出关系
    #     adjacent_relations = find_relation(head_entity, "head")
    #     print(f"Collecting OUTGOING relations direction")

    # print("Adjacent_Relations:", adjacent_relations)

    # 处理关系字符串
    processed_relation = relation.replace(",", "").replace("_", " ").replace("  ", " ")

    # 使用 DPR 模型选择最相似的 k 个关系
    selected_relations_combined = select_DPR_top_k(model, tokenizer, processed_relation, adjacent_relations, k + 1)
    selected_relations = [row[0] for row in selected_relations_combined]

    # 标准化比较关系格式
    normalized_relation = relation.replace(" , ", ".").replace(", ", ".").replace(" ", "_")

    # 去重逻辑
    if normalized_relation in selected_relations:
        selected_relations = selected_relations[1:]
    else:
        selected_relations = selected_relations[:-1]

    print("Selected_relations:", selected_relations)
    return selected_relations


if __name__ == '__main__':

    name_dict_path = "/data/brr/LF_guided/data/CWQ/original_dataset/namedict.json"
    name_dict = load_json(name_dict_path)

    model_path = "/data/brr/WQSP_retrieve_comparison/path_selection/DPR/dpr-question_encoder-single-nq-base"
    tokenizer, model = load_DPR_model(model_path)

    # lf = '( JOIN [ award , award nomination , award ] [ Gold medal ] )'
    # # lf = "( JOIN ( R [ olympics , olympic medal honor , event ] ) ( AND ( JOIN [ olympics , olympic medal honor , medal ] [ Gold medal ] ) ( JOIN ( R [ olympics , olympic athlete , medals won ] ) ( JOIN [ people , person , education ] ( JOIN [ education , education , institution ] [ Dewitt High School ] ) ) ) ) )"
    # head_entity_id = "m.02lpp7"
    # rels = process_first_hop(lf, head_entity_id, gold_relation=None, verbose=False)
    # print (rels)

    # lf1 = "( JOIN [ sports , sports team , team mascot ] [ Lou Seal ] )"
    # lf2 = "( ARGMAX ( JOIN ( R [ sports , sports team , championships ] ) ( JOIN [ sports , sports team , team mascot ] [ Lou Seal ] ) ) [ time , event , start date ] )"
    # entity_map = {"m.03_dwn":"Lou Seal"}
    # previous_hop_tail_entities = get_executed_entities(lf1, entity_map, name_dict)
    # rels = process_subsequent_hop(lf2, previous_hop_tail_entities, gold_relation=None, verbose=False)
    # print (rels)

    relation = 'award, award nomination, award'
    all_relations = ['olympics, olympic demonstration medal honor, medal',
                     'olympics, olympic medal honor, medal',
                     'freebase, user profile, task','common, webpage, topic',
                     'common, image, appears in topic gallery',
                     'base, athletics, athletics championships competition athlete relationship, medal',
                     'type, type, instance',
                     'sports, competitor competition relationship, medal',
                     'user, jg, default domain, olympic medal winner, medal',
                     'base, yupgrade, user, topics']
    selected_relations_combined = select_DPR_top_k(model, tokenizer, relation, all_relations, 3)
    # selected_relations_combined=select_BM25_top_k(processed_relation,all_relations,k+1)
    selected_relations = [row[0] for row in selected_relations_combined]
    print (selected_relations_combined,selected_relations)


