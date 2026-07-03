import json

from ari_kbqa.executor.logic_form_util import lisp_to_sparql
from ari_kbqa.utils.eval_final_new import denormalize_s_expr_new
from ari_kbqa.utils.sparql_execution import execute_query_with_odbc
# from entity_retrieval import surface_index_memory


def generate_json(data_path, output_path):
    data = load_json_1_line(data_path)
    store_json(data, output_path)
    return data


# logical_form=single logical form, map=[question entity name:question entity id],name_dict={entity id:entity name},surface_index=freebase setup
# def convert_to_query(logical_form, map, name_dict, surface_index):
def convert_to_query(logical_form, map, name_dict):
    # logical_form_denormed = denormalize_s_expr_new(logical_form, map, name_dict, surface_index)[0]
    if ", " in logical_form and " , " not in logical_form:
        logical_form = logical_form.replace(", "," , ")
    logical_form_denormed = denormalize_s_expr_new(logical_form, map, name_dict)[0]
    logical_form_denormed = logical_form_denormed.replace('( ', '(').replace(' )', ')')
    query = lisp_to_sparql(logical_form_denormed)
    return query

def combine_dataset(lf_data,map_data):
    for i in range(len(lf_data)):
        index=int(lf_data[i]["index"])
        lf_data[i]["map_data"]=map_data[index]["entity_in_sparql"]
    return lf_data

def search_once_in_freebase(query, name_dict):
    answer_set = execute_query_with_odbc(query)
    # convert set() to list()
    answer_list = list(answer_set)
    answers = []
    if len(answer_list) != 0:
        for i in range(len(answer_list)):
            if answer_list[i] != None:
                entity_id = answer_list[i].replace("http://rdf.freebase.com/ns/", "")
                if entity_id in name_dict:
                    entity_name = name_dict[entity_id]
                    answers.append(entity_name)
                else:
                    answers.append(entity_id)
    return answers


# def search_all_in_freebase(data, name_dict, surface_index):
def search_all_in_freebase(data, name_dict,output_path):
    output_entries = []
    interrupt_num = 0
    with open(output_path, "a", encoding="UTF-8") as file:
        for i in range(interrupt_num, len(data)):
            map={}
            print("searching i=", i, "/", len(data))
            for j in range(len(list(data[i]["map_data"].items()))):
                question_entity_id, question_entity_name = list(data[i]["map_data"].items())[j]
                map[question_entity_name]=question_entity_id
            len_logical_form = len(data[i]["predict_logical_form"])
            logical_forms = data[i]["predict_logical_form"]
            if logical_forms==[]:
                entry = {"index": data[i]["index"], "question": data[i]["question"],
                         "label_logical_form": data[i]["label_logical_form"], "predict_logical_form": logical_forms,
                         "searched_answers": []}
                json.dump(entry, file)
                file.write("\n")
                file.flush()
                output_entries.append(entry)
            else:
                if len_logical_form >= 1:
                    answers = []
                    for j in range(len(logical_forms)):
                        try:
                            # query = convert_to_query(logical_forms[j], map, name_dict, surface_index)
                            query = convert_to_query(logical_forms[j].strip(), map, name_dict)
                            answer = search_once_in_freebase(query, name_dict)
                            answers.append(answer)
                        except Exception as e:
                            print("Error:", e)
                            pass
                    entry = {"index":data[i]["index"],"question": data[i]["question"],"label_logical_form":data[i]["label_logical_form"], "predict_logical_form": logical_forms, "searched_answers": answers}
                    json.dump(entry, file)
                    file.write("\n")
                    file.flush()
                    output_entries.append(entry)
    return output_entries


# def search_all_in_freebase(data, name_dict, surface_index):
def search_all_in_freebase_all(data, name_dict,output_path):
    output_entries = []
    interrupt_num = 0
    with open(output_path, "a", encoding="UTF-8") as file:
        for i in range(interrupt_num, len(data)):
            map={}
            print("searching i=", i, "/", len(data))
            for j in range(len(list(data[i]["map_data"].items()))):
                question_entity_id, question_entity_name = list(data[i]["map_data"].items())[j]
                map[question_entity_name]=question_entity_id
            len_logical_form = len(data[i]["processed_logical_form"])
            logical_forms = data[i]["processed_logical_form"]
            if logical_forms==[]:
                entry = {"index": data[i]["index"], "question": data[i]["question"],
                         "label_logical_form": data[i]["label_logical_form"], "predict_logical_form": logical_forms,
                         "searched_answers": []}
                json.dump(entry, file)
                file.write("\n")
                file.flush()
                output_entries.append(entry)
            else:
                if len_logical_form >= 1:
                    answers = []
                    for j in range(len(logical_forms)):
                        try:
                            # query = convert_to_query(logical_forms[j], map, name_dict, surface_index)
                            query = convert_to_query(logical_forms[j].strip(), map, name_dict)
                            answer = search_once_in_freebase(query, name_dict)
                            answers.append(answer)
                        except Exception as e:
                            print("Error:", e)
                            pass
                    entry = {"index":data[i]["index"],"question": data[i]["question"],"label_logical_form":data[i]["label_logical_form"], "predict_logical_form": logical_forms, "searched_answers": answers}
                    json.dump(entry, file)
                    file.write("\n")
                    file.flush()
                    output_entries.append(entry)
    return output_entries

