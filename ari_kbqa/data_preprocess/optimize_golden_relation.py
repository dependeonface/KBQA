# validate relation
# (some relations in the query might be too large)

import re
import time

from ari_kbqa.utils.sparql_execution import (
    get_in_entities_with_odbc,
    get_in_relations_with_odbc,
    get_label_with_odbc,
    get_out_entities_with_odbc,
    get_out_relations_with_odbc,
)


# dict=name dict
def find_name(entity_id, dict):
    name = ""
    if entity_id in dict:
        name = dict[entity_id]
    else:
        name = get_label_with_odbc(entity_id)
    if name == None:
        name = entity_id
    return name


# type=head/tail
def find_relation(entity_id, type):
    relation = []
    if type == "tail":
        relation = get_in_relations_with_odbc(entity_id)
    elif type == "head":
        relation = get_out_relations_with_odbc(entity_id)
    return relation


# dict=head-relation dict/tail-relation dict, type=head/tail
def find_entity(entity_id, relation, type):
    entity = []
    if type == "tail":
        entity = get_in_entities_with_odbc(entity_id, relation)
    elif type == "head":
        entity = get_out_entities_with_odbc(entity_id, relation)
    return entity


# entities=[entity id 1, entity id 2,...], relations=[relation 1, relation 2,...]
def find_pair_triplets(entities, relations, type):
    golden_triplets = []
    golden_relations = []
    answer_id = []
    for ent in entities:
        for rel in relations:
            new_entities = find_entity(ent, rel, type)
            if new_entities != []:
                golden_triplets.append([ent, rel, new_entities])
                golden_relations.append(rel)
                answer_id.append(new_entities)
    return golden_triplets, golden_relations, answer_id


# entities=[entity id 1, entity id 2,...], relation=relation
def find_pair_triplets_new(entities, relation, type):
    golden_triplets = []
    answer_id = []
    for ent in entities:
        new_entities = find_entity(ent, relation, type)
        if new_entities != []:
            golden_triplets.append([ent, relation, new_entities])
            answer_id.append(new_entities)
    return golden_triplets, answer_id


# question type="composition"
def find_golden_path_for_composition(data, name_dict):
    start_entity_id, _ = list(data["entity_in_sparql"].items())[0]
    start_entities = [start_entity_id]
    reference_relations = data["relation"]
    golden_triplets = []

    ### first step ###
    # <- tail
    answer_name = []
    wqsp_answer = data["wqsp_answer"]
    # search until answer=wqsp_answer, or golden_relation=[]
    while wqsp_answer not in answer_name:
        golden_triplets_tmp, golden_relations, answer_id = find_pair_triplets(start_entities, reference_relations,
                                                                              "tail")
        golden_relations = list(set(golden_relations))
        # golden_triplets + searched triplets
        # reference_relations - golden_relations
        # answer_id -> answer_name
        if golden_triplets_tmp != []:
            golden_triplets += golden_triplets_tmp
        if golden_relations != []:
            for gold_rel in golden_relations:
                reference_relations.remove(gold_rel)
        answer_name = []
        if answer_id != []:
            for ans_id in answer_id:
                for a_id in ans_id:
                    a_name = find_name(a_id, name_dict).lower()
                    answer_name.append(a_name)
            start_entities = []
            for ans_id in answer_id:
                for a_id in ans_id:
                    start_entities.append(a_id)
        if golden_relations == []:
            break
    # print("first gold:",golden_triplets)
    ### second step ###
    # head ->
    label_answer_id = data["answer_id"]
    count_answer_included = 0
    count_second = 0
    # search until all label_answer_id included in answer_id, or golden_relation=[]
    while count_answer_included < len(label_answer_id):
        golden_triplets_tmp, golden_relations, answer_id = find_pair_triplets(start_entities, reference_relations,
                                                                              "head")
        count_second += 1
        golden_relations = list(set(golden_relations))
        # golden_triplets + searched triplets
        # reference_relations - golden_relations
        # answer_id -> answer_name
        if golden_triplets_tmp != []:
            golden_triplets += golden_triplets_tmp
        if golden_relations != []:
            for gold_rel in golden_relations:
                reference_relations.remove(gold_rel)
        if answer_id == [] and count_second == 1:
            break
        # print("second tri:",golden_triplets)
        # print("ans:",answer_id)
        for label_id in label_answer_id:
            for ans_id in answer_id:
                if label_id in ans_id:
                    count_answer_included += 1
        if count_answer_included < len(label_answer_id):
            # update start entities
            if answer_id != []:
                start_entities = []
                for ans_id in answer_id:
                    for a_id in ans_id:
                        start_entities.append(a_id)
            # update count_answer_included
            count_answer_included = 0
        if reference_relations == []:
            break
    return golden_triplets


# question type="conjunction"
def find_golden_path_for_conjunction(data):
    start_entity_id, _ = list(data["entity_in_sparql"].items())[0]
    start_entities = [start_entity_id]
    reference_relations = data["relation"]
    golden_triplets = []

    # head ->
    label_answer_id = data["answer_id"]
    count_answer_included = 0
    # search until all label_answer_id included in answer_id, or golden_relation=[]
    while count_answer_included < len(label_answer_id):
        golden_triplets_tmp, golden_relations, answer_id = find_pair_triplets(start_entities, reference_relations,
                                                                              "head")
        golden_relations = list(set(golden_relations))
        # golden_triplets + searched triplets
        # reference_relations - golden_relations
        # answer_id -> answer_name
        if golden_triplets_tmp != []:
            golden_triplets += golden_triplets_tmp
        if golden_relations != []:
            for gold_rel in golden_relations:
                reference_relations.remove(gold_rel)
        for label_id in label_answer_id:
            for ans_id in answer_id:
                if label_id in ans_id:
                    count_answer_included += 1
        if count_answer_included < len(label_answer_id):
            # update start entities
            if answer_id != []:
                start_entities = []
                for ans_id in answer_id:
                    for a_id in ans_id:
                        start_entities.append(a_id)
            # update count_answer_included
            count_answer_included = 0
        if reference_relations == []:
            break
    return golden_triplets


# data=one question
def find_golden_path_for_one_question(data, name_dict):
    golden_triplets = []
    # type="composition"/"conjunction"
    type = data["question_type"]
    # if type="composition", tail->head->head->head
    if type == "composition":
        golden_triplets = find_golden_path_for_composition(data, name_dict)
    elif type == "conjunction":
        golden_triplets = find_golden_path_for_conjunction(data)
    elif type == "superlative":
        golden_triplets = find_golden_path_for_conjunction(data)
    return golden_triplets


# data=one question with sparql
def decide_relation_sequence(data):
    # delete irrelevant relation
    sparql = data["sparql"]
    delete_substring = sparql.split("?x .")[-1]
    sparql = sparql.replace(delete_substring, "")
    # split sparql with "ns:"
    split_sparql = sparql.split("ns:")
    delete_list = []
    for split in split_sparql:
        if "SELECT" in split or "WHERE" in split or "PREFIX" in split or "(" in split or ")" in split:
            delete_list.append(split)
    for delete in delete_list:
        split_sparql.remove(delete)

    # label the split relations and entities
    type_label = []
    for split in split_sparql:
        if split.startswith("m.") or split.startswith("g."):
            type_label.append("entity")
        else:
            type_label.append("relation")
    # reverse the sequence of relation before start entity
    first_entity_index = type_label.index("entity")
    new_split = []
    if first_entity_index != 0:
        reverse_split = split_sparql[0:first_entity_index]
        reverse_split.reverse()
        new_split = reverse_split + split_sparql[first_entity_index + 1:]
    else:
        new_split = split_sparql
    # compare sparql split with relations
    reference_relations = data["relation"]
    for split in new_split:
        if split.startswith("m.") or split.startswith("g."):
            new_split.remove(split)
    new_relation = []
    for split in new_split:
        for rel in reference_relations:
            if rel in split:
                new_relation.append(rel)
                break
    return new_relation, first_entity_index


# data=one question
def find_golden_path_for_one_question_new(data):
    start_entity_id, _ = list(data["entity_in_sparql"].items())[0]
    start_entities = [start_entity_id]
    golden_triplets = []
    # composition->tail_length!=0, conjunction/superlative->tail_length=0
    reference_relations, tail_length = decide_relation_sequence(data)
    if tail_length != 0:
        for i in range(tail_length):
            golden_triplets_tmp, answer_id = find_pair_triplets_new(start_entities, reference_relations[i], "tail")
            if golden_triplets_tmp != []:
                golden_triplets += golden_triplets_tmp
            if answer_id != []:
                start_entities = []
                for ans_id in answer_id:
                    for a_id in ans_id:
                        start_entities.append(a_id)
    for i in range(tail_length, len(reference_relations)):
        golden_triplets_tmp, answer_id = find_pair_triplets_new(start_entities, reference_relations[i], "head")
        if golden_triplets_tmp != []:
            golden_triplets += golden_triplets_tmp
        if answer_id != []:
            start_entities = []
            for ans_id in answer_id:
                for a_id in ans_id:
                    start_entities.append(a_id)
    return golden_triplets, reference_relations



def find_golden_path_for_all_questions(data, name_dict):
    output_entries = []
    output_path = "/data/brr/CWQ/data_preprocess/processed_dataset/mid/CWQ_golden_train_1line_10000.json"
    with open(output_path, "a", encoding="UTF-8") as file:
        for i in range(interrupt_num, len(data)):
            print("i=", i, "/", len(data))
            sys.stdout.flush()
            if i in skip_list:
                continue
            if len(data[i]["relation"]) >= 5:
                continue
            if None in data[i]["answer_name"]:
                continue
            golden_triplets = find_golden_path_for_one_question(data[i], name_dict)
            entry = {"index": i, "question": data[i]["question"], "triplets": golden_triplets}
            json.dump(entry, file)
            file.write("\n")
            output_entries.append(entry)
    return output_entries


skip_list = []


def find_golden_path_for_all_questions_new(data):
    output_entries = []
    output_path = "/data/brr/CWQ/data_preprocess/processed_dataset/mid/test/CWQ_golden_test_1line_new.json"
    interrupt_num = 0
    with open(output_path, "a", encoding="UTF-8") as file:
        for i in range(interrupt_num, len(data)):
            print("i=", i, "/", len(data))
            sys.stdout.flush()
            if i in skip_list:
                continue
            golden_triplets, relations = find_golden_path_for_one_question_new(data[i])
            entry = {"index": i, "question": data[i]["question"], "triplets": golden_triplets, "relations": relations}
            json.dump(entry, file)
            file.write("\n")
            output_entries.append(entry)
    return output_entries


if __name__ == '__main__':
    # load train dataset
    train_data_path = "/data/brr/CWQ/data_preprocess/processed_dataset/CWQ_train_extracted.json"
    train_data = load_json(train_data_path)

    # load test dataset
    test_data_path="/data/brr/CWQ/data_preprocess/processed_dataset/CWQ_test_extracted.json"
    test_data=load_json(test_data_path)

    # load name dicts
    name_dict_path = "/data/brr/CWQ/data_preprocess/original_dataset/namedict.json"
    name_dict = load_json(name_dict_path)
    added_name_dict_path = "/data/brr/CWQ/data_preprocess/processed_dataset/added_name_dict.json"
    added_name_dict = load_json(added_name_dict_path)

    # # load entity-relation dicts
    # head_dict_path = "/data/brr/CWQ/data_preprocess/original_dataset/grouped_head_dict.json"
    # head_dict = load_json(head_dict_path)
    # head_relation_dict_path = "/data/brr/CWQ/data_preprocess/original_dataset/grouped_head_relation_dict.json"
    # head_relation_dict = load_json(head_relation_dict_path)
    # tail_dict_path = "/data/brr/CWQ/data_preprocess/original_dataset/grouped_tail_dict.json"
    # tail_dict = load_json(tail_dict_path)
    # tail_relation_dict_path = "/data/brr/CWQ/data_preprocess/original_dataset/grouped_tail_relation_dict.json"
    # tail_relation_dict = load_json(tail_relation_dict_path)

    # search
    # id = "m.024902"
    # rel = "architecture.architect.structures_designed"

    # output_entries = find_golden_path_for_one_question(train_data[1827], name_dict)
    # output = find_golden_path_for_all_questions(train_data, name_dict)
    # print(output)
    # find_golden_path_for_one_question_new(train_data[100])
    find_golden_path_for_all_questions_new(test_data)
