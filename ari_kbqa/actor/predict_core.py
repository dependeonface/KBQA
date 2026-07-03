import json
import itertools
import re

import numpy as np
import torch

from ari_kbqa.actor.search_in_freebase import convert_to_query
from ari_kbqa.actor.search_kb_topk import process_first_hop, process_subsequent_hop
from ari_kbqa.executor.sparql_executor import execute_query_with_odbc
from ari_kbqa.paths import NAMEDICT
from ari_kbqa.similarity_check.retrieve import select_DPR_top_k
from ari_kbqa.utils.json_utils import load_json

# response vector=[[res1,score1],[res2,score2],...],responses=[res1,res2]
def extract_response(response_vector):
    responses = []
    for i in range(len(response_vector)):
        responses.append(response_vector[i][0])
    return responses

def wrap_prompt(prompt):
    wrapped_prompt = [{"role": "user", "content": prompt}]
    return wrapped_prompt

def extract_probability(response_vector):
    logits = []
    for i in range(len(response_vector)):
        logits.append(response_vector[i][1])
    logits = np.array(logits)
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)
    return probabilities

# if [EOS] probability max, stop the iteration
def determine_EOS(response, probabilities):
    flag = 1
    EOS_index = []
    for i in range(len(response)):
        if response[i] == "[ EOS ]":
            EOS_index.append(i)
    sum_probabilities = sum(probabilities)
    EOS_probabilities = 0
    for i in range(len(EOS_index)):
        EOS_probabilities += probabilities[EOS_index[i]]
    other_probabilities = sum_probabilities - EOS_probabilities
    if EOS_probabilities >= other_probabilities:
        flag = 0
    return flag

def reverse_mapping_key_value(data):
    for i in range(len(data)):
        map = {}
        for j in range(len(list(data[i]["map_data"].items()))):
            question_entity_id, question_entity_name = list(data[i]["map_data"].items())[j]
            map[question_entity_name] = question_entity_id
        data[i]["map_data"] = map
    return data

# interact with KB, and filter the non-executable
def filter_non_executable(response, score, map, name_dict):
    filtered_response = []
    filtered_score = []
    for i in range(len(response)):
        # [ EOS ] condition
        if response[i] == "[ EOS ]":
            filtered_response.append(response[i])
            filtered_score.append(score[i])
        # not [ EOS ] condition, filter the error/non-executable logical form expressions
        else:
            try:
                query = convert_to_query(response[i], map, name_dict)
                answers = list(execute_query_with_odbc(query))
            except Exception as e:
                print("Error:", e)
                answers = []
            if answers != [] and answers != [None]:
                filtered_response.append(response[i])
                filtered_score.append(score[i])
    return filtered_response, filtered_score


# interact with KB, and filter the non-executable
def filter_non_executable_without_score(response, map, name_dict):
    filtered_response = []
    for i in range(len(response)):
        try:
            query = convert_to_query(response[i], map, name_dict)
            answers = list(execute_query_with_odbc(query))
        except Exception as e:
            print("Error:", e)
            answers = []
        if answers != [] and answers != [None]:
            filtered_response.append(response[i])
    return filtered_response


# extract the last entity for further comparison
def extract_last_relation(logical_form):
    pattern_1 = r'JOIN\s*\[.*?\]\s*(?:\[[^\]]*\])?|\bJOIN\s*\(.*?\)(?:\s*\[[^\]]*\])?'
    matches = re.findall(pattern_1, logical_form)
    first_match = [match.strip() for match in matches if match.strip()][0]
    pattern_2 = r'\[\s*([^\]]+)\s*\]'
    matches = re.findall(pattern_2, first_match)
    second_match = [match.strip() for match in matches if match.strip()][0]
    return second_match


# compare with existing relations in KBs and return top-k results
def search_relations(relation, all_relations, k, model, tokenizer):
    selected_relations_combined = select_DPR_top_k(model, tokenizer, relation, all_relations, k + 1)
    # selected_relations_combined=select_BM25_top_k(processed_relation,all_relations,k+1)
    selected_relations = [row[0] for row in selected_relations_combined]
    return selected_relations


# map the first class of relation to domain
def map_relation_to_KB(relation, all_KB_relations):
    # xx.xx.xx.xx get the first two (xx.xx)
    relation = relation.replace(" , ", ".")
    relation = relation.replace(", ", ".")
    relation = relation.replace(" ", "_")
    try:
        new_relation_key = ""
        if relation.count(".") >= 3:
            new_relation_split = relation.split(".")[0:2]
            new_relation_key = ".".join(new_relation_split)
        elif relation.count(".") == 2:
            new_relation_key = relation.split(".")[0]
        new_relations = all_KB_relations[new_relation_key]
        # filter those xx.xx
        all_relations = []
        for rel in new_relations:
            if rel.count(".") > 1:
                all_relations.append(rel)
    except Exception as e:
        print("Error:", e)
        all_relations = []
    return all_relations


# correct entity errors
def correct_entity_for_logical_form(prompt, logical_form):
    pattern = r'the start entitiy: (.*?), and the premise'
    prompt_entity = re.findall(pattern, prompt)[0].strip()
    logical_form_entity = logical_form.split("[")[-1].split("]")[0].strip()
    if logical_form != "[ EOS ]":
        if prompt_entity != logical_form_entity:
            logical_form = logical_form.replace(logical_form_entity, prompt_entity)
            print("corrected:", logical_form)
    return logical_form


# replace the original logical form with searched relations with top-k similarity
def replace_logical_form(logical_form, last_relation, candidate_relations):
    replaced_logical_forms = []
    for rel in candidate_relations:
        rel = rel.replace(".", " , ")
        rel = rel.replace("_", " ")
        replaced_lf = logical_form.replace(last_relation, rel)
        replaced_logical_forms.append(replaced_lf)
    return replaced_logical_forms


# if after filter logical form=[], replace the original logical forms with semantically similar candidates
def process_intermediate_non_executable(non_executable_logical_forms, all_relations, k):
    new_logical_forms = []
    for lf in non_executable_logical_forms:
        try:
            last_relation = extract_last_relation(lf)
            KB_relations = map_relation_to_KB(last_relation, all_relations)
            candidate_relations = search_relations(last_relation, KB_relations, k, model, tokenizer)
            replaced_lfs = replace_logical_form(lf, last_relation, candidate_relations)
            new_logical_forms += replaced_lfs
        except Exception as e:
            print("Error:", e)
            new_logical_forms += []
    return new_logical_forms

def reflection_finetuning_prompt(q, e_t, LF_prev, U):
    '''
        Question: {q}
        Topic entity: {e_t}
        Previous Logical Form: {LF_prev}
        Valid KB Relationships: {U}
    '''

    prompt = """

    You are a KBQA validator, please perform Logical Form Validation & Correction Task. 
        Given the following input:
        Question: {}
        Topic entity: {}
        Previous Logical Form: {}
        Valid KB Relationships: {}   
    Please select the correct relation from Valid KB Relationships 

        """.format(q, e_t, LF_prev, U)

    return prompt

def reflection_reason_finetuning_prompt(q, e_t, LF_prev, U):
    '''
        Question: {q}
        Topic entity: {e_t}
        Previous Logical Form: {LF_prev}
        Valid KB Relationships: {U}
    '''

    prompt = """

    You are a KBQA validator, please perform Logical Form Validation & Correction & Reasoning Task. 
        Given the following input:
        Question: {}
        Topic entity: {}
        Previous Logical Form: {}
        Valid KB Relationships: {}   
    Please select the correct relation from Valid KB Relationships and output the reason. 

        """.format(q, e_t, LF_prev, U)

    return prompt

def convert_relation(relation):
    parts = relation.split('.')
    converted_parts = [part.replace('_', ' ') for part in parts]
    return ', '.join(converted_parts)

def convert_relation_list(relation_list):
    return [convert_relation(rel) for rel in relation_list]

def get_executed_entities(logical_form, entity_map, name_dict):
    """执行逻辑形式获取尾实体，先修正实体格式"""
    try:
        # 首先修正逻辑形式中的实体格式
        # print("start get_executed_entities")
        # corrected_logical_form = correct_entity_for_logical_form(entity_map, logical_form)
        # print("corrected_logical_form:", corrected_logical_form)
        # if corrected_logical_form != logical_form:
        #     print(f"修正实体格式: '{logical_form}' -> '{corrected_logical_form}'")

        # 创建映射
        map_data = {}
        for entity_id, entity_name in entity_map.items():
            # map_data[entity_name] = entity_id
            map_data[entity_id] = entity_name
            # print("map_data:", map_data)
        query = convert_to_query(logical_form, map_data, name_dict)
        # print("query:", query)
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
    
def get_dpr_embedding(model, tokenizer, text):
    """使用DPR模型获取文本的向量表示"""
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.pooler_output
    return embeddings.cpu().numpy()

def calculate_candidate_scores(initial_response_backup, initial_probability, candidate_relations, model, tokenizer):
    """
    计算候选关系的分数
    score(r) = sum(r_vector * lf_vector * probability for all lf)
    """
    # 获取所有逻辑形式的向量表示
    lf_embeddings = []
    for lf in initial_response_backup:
        lf_embedding = get_dpr_embedding(model, tokenizer, lf)
        lf_embeddings.append(lf_embedding)
    
    # 获取所有候选关系的向量表示
    relation_embeddings = []
    for relation in candidate_relations:
        rel_embedding = get_dpr_embedding(model, tokenizer, relation)
        relation_embeddings.append(rel_embedding)
    
    # 计算每个候选关系的分数
    relation_scores = []
    for i, rel_embedding in enumerate(relation_embeddings):
        score = 0.0
        # 检查逻辑形式和概率的长度
        if len(lf_embeddings) != len(initial_probability):
            print(f"Warning: Length mismatch - lf_embeddings: {len(lf_embeddings)}, initial_probability: {len(initial_probability)}")
            continue  # 跳过此候选关系的评分
        
        for j, lf_embedding in enumerate(lf_embeddings):
            # 计算余弦相似度
            similarity = np.dot(rel_embedding.flatten(), lf_embedding.flatten()) / (
                np.linalg.norm(rel_embedding.flatten()) * np.linalg.norm(lf_embedding.flatten())
            )
            # 加权求和
            score += similarity * initial_probability[j]
        relation_scores.append((candidate_relations[i], score))
    
    # 按分数从大到小排序
    relation_scores.sort(key=lambda x: x[1], reverse=True)
    
    return relation_scores

def extract_reason_response(response_vector):
    """
    从response_vector中提取'Correct relation: '之后的关系内容
    response_vector格式: [('Correct relation: xxx. \nReason: ...', score), ...]
    返回去重后的关系列表
    """
    relations = []
    
    for response_tuple in response_vector:
        # 获取响应文本（元组的第一个元素）
        response_text = response_tuple[0]
        
        # 查找'Correct relation: '的位置
        if 'Correct relation: ' in response_text:
            # 提取'Correct relation: '之后的内容
            start_idx = response_text.find('Correct relation: ') + len('Correct relation: ')
            remaining_text = response_text[start_idx:]
            
            # 找到第一个句号、换行符或其他结束标记的位置
            end_markers = ['. ', '.\n', '\n', '.']
            end_idx = len(remaining_text)  # 默认到字符串末尾
            
            for marker in end_markers:
                marker_idx = remaining_text.find(marker)
                if marker_idx != -1 and marker_idx < end_idx:
                    end_idx = marker_idx
            
            # 提取关系文本并清理空白字符
            relation = remaining_text[:end_idx].strip()
            if relation:  # 确保不是空字符串
                relations.append(relation)
    
    # 去重并保持原有顺序
    unique_relations = []
    for relation in relations:
        if relation not in unique_relations:
            unique_relations.append(relation)
    
    return unique_relations


# # 方法1: 关系直接选择topk
# def response_with_question(question, topic_entity_dict, actor_model, reflect_model, model, tokenizer):

#     name_dict = load_json(str(NAMEDICT))  # noqa: F811
#     map_data = {}
#     for entity_id, entity_name in name_dict.items():
#         map_data[entity_name] = entity_id
        
#     prompt_template_generation = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entitiy: (**a single topic entity**), and the premise : (**previous-hop logical form**). \nYou need to perform the following task.\ntask 1: You are asked to generate logical form based on the question, the start entitiy and the given premise.   \n"
#     # prompt_generation_for_replacement = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entitiy: (**a single topic entity**), and the premise : (**previous-hop logical form**) [ CLS ]. \nYou need to perform the following task.\ntask 1: You are asked to generate logical form based on the question, the start entitiy and the given premise.   \n"
#     # replace (**question**),(**all topic entities**),(**path-level logical forms**)
#     prompt_template_assembly = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entities: (**all topic entities**), and the Premises: \n(**path-level logical forms**). \nYou need to perform the following task.\ntask 1: You are asked to generate the final logical form based on the question, the start entities, and the given Premises.      \n"
#     instruction = "Please follow the instructions.\n"
#     topic_entities_list = list(topic_entity_dict.values())
#     print("topic_entities_list: ", topic_entities_list)
#     reverse_entity_dict = {}
#     for key, value in topic_entity_dict.items():
#         reverse_entity_dict[value] = key
        
#     response_one_question = []
#     # hop-wise generation
#     for ent in topic_entities_list:
#         print("\nStep-wise generating logical forms for entity "+ent+"...")
#         # prompt for generation
#         prompt_generation = prompt_template_generation.replace("(**question**)", question)
#         prompt_generation = prompt_generation.replace("(**a single topic entity**)", ent)
#         prompt_generation_for_replacement = prompt_generation.replace("(**previous-hop logical form**)", "(**previous-hop logical form**) [ CLS ]")
#         prompt_generation = prompt_generation.replace("(**previous-hop logical form**)", "[ CLS ]")
#         # print("prompt_generation:", prompt_generation)
#         wrapped_prompt = wrap_prompt(instruction + prompt_generation)
#         # print("wrapped_prompt:", wrapped_prompt)
#         initial_response_vector = actor_model.chat(wrapped_prompt)
#         initial_response = extract_response(initial_response_vector)
#         initial_probability = extract_probability(initial_response_vector)
#         for m in range(len(initial_response)):
#             initial_response[m] = correct_entity_for_logical_form(prompt_generation, initial_response[m])
#         print("Initial Response:", initial_response)
#         print("Initial Probability:", initial_probability)
#         # print("LLM generating for the first hop:\n", "\n".join(initial_response))
#         initial_response_backup = initial_response
#         print("Checking whether executable......")
#         initial_response, initial_probability = filter_non_executable(initial_response, initial_probability,
#                                                                         reverse_entity_dict, {})
#         print("Initial filtered:",initial_response)
#         # 初始提取出可执行的logical form,如果逻辑形式可以执行
#         head_entity_id = reverse_entity_dict[ent]

#         if initial_response != []:
#             print("The executable results:\n", "\n".join(initial_response))
#         else:
#             print("First-hop No executable results!!!!!!!!!!!!!!")
#             print("Comparing with all relations in Freebase Knowledge Base...")
#             rels = process_first_hop(initial_response_backup[0], head_entity_id, gold_relation=None, verbose=False)  # 应该是initial_response_backup
#             # 进行验证
#             last_relation = rels['last_relation'].replace(' ,', ',')
#             candidate_relation = convert_relation_list(rels['candidate_relations'])
#             if len(candidate_relation) <= 40:
#                 candidate_relation_top40 = candidate_relation
#             else:
#                 candidate_relation_top40 = search_relations(last_relation, candidate_relation, 40)
#             candidate_relation_top40 = '|'.join(list(set(candidate_relation_top40)))
#             print("Candidate relations: ", candidate_relation_top40)
#             reflect_prompt_generation = reflection_finetuning_prompt(question, ent, "[CLS]", candidate_relation_top40)
#             reflect_wrapped_prompt = wrap_prompt(instruction + reflect_prompt_generation)
#             initial_reflect_response_vector = reflect_model.chat(reflect_wrapped_prompt)
#             initial_reflect_response = extract_response(initial_reflect_response_vector)
#             # initial_reflect_response =  [x.replace(',',' ,') for x in initial_reflect_response]
#             # last_relation = rels['last_relation'].replace(',', ' ,')
#             # last_relation = last_relation.replace(',', ' ,')
#             print("Initial reflect replaced:", initial_reflect_response)
#             print("Last relation:", last_relation)
#             initial_response_backup_ = []
#             for value in initial_reflect_response:
#                 initial_response_backup_.append(initial_response_backup[0].replace(last_relation,value))
#             initial_response = initial_response_backup_
#             initial_response = filter_non_executable_without_score(initial_response, reverse_entity_dict, name_dict)
#             initial_response = list(dict.fromkeys(initial_response)) # 去重
#             print("Initial reflect filtered response: ", initial_response)

#         # mid hop
#         mid_response = initial_response
#         last_response = []  # get last paths to assemble logical forms
#         count = 0

#         # end: (1) [EOS] is the only output (2) max loop=3
#         while mid_response != []:
#             print("Count:", count)
#             if count >= 3:
#                 last_response += mid_response
#                 break
#             count += 1
            
#             tmp_response = []
#             for res in mid_response:
#                 replaced_prompt = prompt_generation_for_replacement.replace("(**previous-hop logical form**)", res)
#                 # print("replaced_prompt: ", replaced_prompt)
#                 wrapped_prompt = wrap_prompt(instruction + replaced_prompt)
#                 # print("wrapped_prompt: ", wrapped_prompt)
#                 t_response_vector = actor_model.chat(wrapped_prompt)
#                 t_response = extract_response(t_response_vector)
#                 t_probability = extract_probability(t_response_vector)
#                 print("Mid hop ini_response: ", t_response)
#                 for m in range(len(t_response)):
#                     t_response[m] = correct_entity_for_logical_form(replaced_prompt, t_response[m])
#                 # print("LLM generating for the "+number_mapping[str(count)]+" hop:\n","\n".join(t_response))
#                 t_response_backup = t_response
#                 # print("Checking whether the generation results are executable...")
#                 t_response, t_probability = filter_non_executable(t_response, t_probability, reverse_entity_dict, {})
#                 if t_response != []:
#                     print("The mid—hop executable results:\n", "\n".join(t_response))
#                 else:
#                     print("Mid-hop No executable results!!!!!!!!!!!!!!")
#                     print("Comparing with all relations in Freebase Knowledge Base...")
#                     try:
#                         # print("Mid-hop No executable result: ", t_response_backup[0])
#                         # previous_hop_tail_entities = get_executed_entities(res, head_entity_id, name_dict)
#                         previous_hop_tail_entities = get_executed_entities(res, reverse_entity_dict, name_dict)
#                         print("previous_hop_tail_entities: ", previous_hop_tail_entities)
#                         rels = process_subsequent_hop(t_response_backup[0], previous_hop_tail_entities, gold_relation=None, verbose=False)
#                         last_relation = rels['last_relation'].replace(' ,', ',')
#                         candidate_relation = convert_relation_list(rels['candidate_relations'])
#                         # print("Candidate relations: ", candidate_relation)
#                         if len(candidate_relation) <= 40:
#                             candidate_relation_top40 = candidate_relation
#                         else:
#                             candidate_relation_top40 = search_relations(last_relation, candidate_relation, 40)
#                         # candidate_relation_top40 = '|'.join(candidate_relation_top40)
#                         candidate_relation_top40 = '|'.join(list(set(candidate_relation_top40)))
#                         print("Candidate relations: ", candidate_relation_top40)
#                         res_ = res.replace(' ,', ',')
#                         reflect_prompt_generation = reflection_finetuning_prompt(question,ent,res_,candidate_relation_top40)
#                         # print("Reflect_prompt: ", reflect_prompt_generation)
#                         # reflect_prompt_generation = reflection_finetuning_prompt(question,ent,res,candidate_relation_top40)
#                         reflect_wrapped_prompt = wrap_prompt(instruction + reflect_prompt_generation)
#                         initial_reflect_response_vector = reflect_model.chat(reflect_wrapped_prompt)
#                         print("Mid reflect_response_vector:", initial_reflect_response_vector)
#                         initial_reflect_response = extract_response(initial_reflect_response_vector)
#                         print("Mid reflect rel:", initial_reflect_response)
#                         # print("Last relation:", last_relation)
#                         # initial_reflect_response = [x.replace(',', ' ,') for x in initial_reflect_response]
#                         # last_relation = last_relation.replace(',', ' ,')
#                         t_response_backup_ = []
#                         for value in initial_reflect_response:
#                             t_response_backup_.append(t_response_backup[0].replace(last_relation, value))
#                         print("Mid reflect response:", t_response_backup_)
#                         t_response = t_response_backup_
#                         t_response = filter_non_executable_without_score(t_response, reverse_entity_dict, name_dict)
#                         print("Mid reflect filtered response:", t_response)
#                     except:
#                         print("can't retrieve rels")
#                         pass

#                     # t_response = process_intermediate_non_executable_(t_response_backup, all_relations, k,model,tokenizer)

#                     # print("Compared results:\n", "\n".join(t_response))
#                     # print("Checking whether the generation results are executable...")
#                     # t_response = filter_non_executable_without_score(t_response, reverse_entity_dict, name_dict)
#                     # if t_response != []:
#                     #     print("The executable results:\n", "\n".join(t_response))
#                     # else:
#                     #     print("No executable results.")
#                 # if flag==1 (EOS probability small), continue looping
#                 print("determine_EOS:", determine_EOS(t_response, t_probability))
#                 if determine_EOS(t_response, t_probability) == 1: # 1. 只有EOS， 2. EOS和可执行，如果p(eos)>p(l_excutable)，则determine_EOS(t_response, t_probability)=0
#                     tmp_response += t_response
#                 # if flag==0 (EOS probability big), stop adding t_response to the next loop
#                 else:
#                     last_response.append(res)    # 如果结束循环，直接用上一跳的lf
#             mid_response = list(filter(lambda x: x != "[ EOS ]", tmp_response))  # 滤掉EOS的过程
#             print("Mid Response:", mid_response)
#         print("The generation ends for entity " + ent + ".\n")
#         # print("Last Response:", last_response)
#         response_one_entity = list(set(last_response))
#         if last_response!=[]:
#             print("The path-level logical form for "+ent+" is:\n", "\n".join(response_one_entity))
#         if response_one_entity != []:
#             response_one_question.append(response_one_entity)
      
#     combined_paths = ['\n'.join(item) for item in itertools.product(*response_one_question)]
#     union_prompts = []

#     # final response
#     prompt_assembly=prompt_template_assembly.replace("(**question**)",question)
#     prompt_assembly=prompt_assembly.replace("(**all topic entities**)",",".join(topic_entities_list))
#     prompt_assembly_for_replacement=prompt_assembly
#     for path in combined_paths:
#         prompt_assembly = prompt_assembly_for_replacement.replace("(**path-level logical forms**)", path)
#         union_prompts.append(prompt_assembly)
#     final_logical_forms = []
#     print("Performing assembly for the final logical form...")
#     for prompt in union_prompts:
#         wrapped_prompt = wrap_prompt(instruction + prompt)
#         final_response_vector = actor_model.chat(wrapped_prompt)
#         final_response = extract_response(final_response_vector)
#         final_logical_forms += final_response
#     print("The final logical form is:\n","\n".join(final_logical_forms))
#     final_logical_forms = list(set(final_logical_forms))

#     return final_logical_forms

## 方法2: 关系选择概率求和topk
def response_with_question(question, topic_entity_dict, actor_model, reflect_model, model, tokenizer):

    name_dict = load_json(str(NAMEDICT))  # noqa: F811
    map_data = {}
    for entity_id, entity_name in name_dict.items():
        map_data[entity_name] = entity_id
        
    prompt_template_generation = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entitiy: (**a single topic entity**), and the premise : (**previous-hop logical form**). \nYou need to perform the following task.\ntask 1: You are asked to generate logical form based on the question, the start entitiy and the given premise.   \n"
    # prompt_generation_for_replacement = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entitiy: (**a single topic entity**), and the premise : (**previous-hop logical form**) [ CLS ]. \nYou need to perform the following task.\ntask 1: You are asked to generate logical form based on the question, the start entitiy and the given premise.   \n"
    # replace (**question**),(**all topic entities**),(**path-level logical forms**)
    prompt_template_assembly = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entities: (**all topic entities**), and the Premises: \n(**path-level logical forms**). \nYou need to perform the following task.\ntask 1: You are asked to generate the final logical form based on the question, the start entities, and the given Premises.      \n"
    instruction = "Please follow the instructions.\n"
    topic_entities_list = list(topic_entity_dict.values())
    print("topic_entities_list: ", topic_entities_list)
    reverse_entity_dict = {}
    for key, value in topic_entity_dict.items():
        reverse_entity_dict[value] = key
        
    ## WQSP llama2-7b reflect 
    response_one_question = []
    # hop-wise generation
    for ent in topic_entities_list:
        print("\nStep-wise generating logical forms for entity "+ent+"...")
        # prompt for generation
        prompt_generation = prompt_template_generation.replace("(**question**)", question)
        prompt_generation = prompt_generation.replace("(**a single topic entity**)", ent)
        prompt_generation_for_replacement = prompt_generation.replace("(**previous-hop logical form**)", "(**previous-hop logical form**) [ CLS ]")
        prompt_generation = prompt_generation.replace("(**previous-hop logical form**)", "[ CLS ]")
        # print("prompt_generation:", prompt_generation)
        wrapped_prompt = wrap_prompt(instruction + prompt_generation)
        # print("wrapped_prompt:", wrapped_prompt)
        initial_response_vector = actor_model.chat(wrapped_prompt)
        initial_response = extract_response(initial_response_vector)
        initial_probability = extract_probability(initial_response_vector)
        for m in range(len(initial_response)):
            initial_response[m] = correct_entity_for_logical_form(prompt_generation, initial_response[m])
        print("Initial Response:", initial_response)
        print("Initial Probability:", initial_probability)
        # print("LLM generating for the first hop:\n", "\n".join(initial_response))
        initial_response_backup = initial_response
        # print("Initial Response backup:", initial_response_backup)
        print("Checking whether executable......")
        initial_response, initial_probability_backup = filter_non_executable(initial_response, initial_probability,
                                                                        reverse_entity_dict, {})
        
        print("Initial filtered:",initial_response)
        # 初始提取出可执行的logical form,如果逻辑形式可以执行
        head_entity_id = reverse_entity_dict[ent]

        if initial_response != []:
            print("The executable results:\n", "\n".join(initial_response))
        else:
            print("First-hop No executable results!!!!!!!!!!!!!!")
            print("Comparing with all relations in Freebase Knowledge Base...")
            rels = process_first_hop(initial_response_backup[0], head_entity_id, gold_relation=None, verbose=False)  # 应该是initial_response_backup
            # 进行验证
            last_relation = rels['last_relation'].replace(' ,', ',')
            candidate_relation = convert_relation_list(rels['candidate_relations'])
            
            # 计算候选关系的分数并排序
            print("Computing relation scores...")
            relation_scores = calculate_candidate_scores(initial_response_backup, initial_probability, candidate_relation, model, tokenizer)
            print(f"Relation scores #{len(relation_scores)}:",relation_scores)
            # 取前40个
            candidate_relation_topk = [rel for rel, score in relation_scores[:40]]
            # print("candidate_relation_topk:",candidate_relation_topk)
            candidate_relation_topk_str = '|'.join(list(set(candidate_relation_topk)))
            print(f"Candidate relations #{len(candidate_relation_topk_str)}: ", candidate_relation_topk_str)
            
            reflect_prompt_generation = reflection_finetuning_prompt(question, ent, "[CLS]", candidate_relation_topk_str)
            reflect_wrapped_prompt = wrap_prompt(instruction + reflect_prompt_generation)
            initial_reflect_response_vector = reflect_model.chat(reflect_wrapped_prompt)
            initial_reflect_response = extract_response(initial_reflect_response_vector)
            initial_reflect_response = [x.replace(',', ' ,') for x in initial_reflect_response] # Only for actor llama2-7b
            last_relation = last_relation.replace(',', ' ,') # Only for actor llama2-7b
            print("Initial reflect replaced:", initial_reflect_response)
            print("Last relation:", last_relation)
            initial_response_backup_ = []
            for value in initial_reflect_response:
                initial_response_backup_.append(initial_response_backup[0].replace(last_relation,value))
            initial_response = initial_response_backup_
            initial_response = filter_non_executable_without_score(initial_response, reverse_entity_dict, name_dict)
            initial_response = list(dict.fromkeys(initial_response)) # 去重
            print("Initial reflect filtered response: ", initial_response)

        # mid hop
        mid_response = initial_response
        last_response = []  # get last paths to assemble logical forms
        count = 0

        # end: (1) [EOS] is the only output (2) max loop=3
        while mid_response != []:
            print("Count:", count, ".\n")
            if count >= 3:
                last_response += mid_response
                break
            count += 1
            
            tmp_response = []
            for res in mid_response:
                replaced_prompt = prompt_generation_for_replacement.replace("(**previous-hop logical form**)", res)
                # print("replaced_prompt: ", replaced_prompt)
                wrapped_prompt = wrap_prompt(instruction + replaced_prompt)
                t_response_vector = actor_model.chat(wrapped_prompt)
                t_response = extract_response(t_response_vector)
                t_probability = extract_probability(t_response_vector)
                print("Mid ini_response: ", t_response)
                print("Mid ini_probability: ", t_probability)
                for m in range(len(t_response)):
                    t_response[m] = correct_entity_for_logical_form(replaced_prompt, t_response[m])
                # print("LLM generating for the "+number_mapping[str(count)]+" hop:\n","\n".join(t_response))
                t_response_backup = t_response
                print("Checking whether the generation results are executable...")
                t_response, t_probability_backup = filter_non_executable(t_response, t_probability, reverse_entity_dict, {})

                if t_response != []:
                    print("The mid—hop executable results:\n", "\n".join(t_response))
                else:
                    print("Mid-hop No executable results!!!!!!!!!!!!!!")
                    print("Comparing with all relations in Freebase Knowledge Base...")
                    try:
                        # previous_hop_tail_entities = get_executed_entities(res, head_entity_id, name_dict)
                        previous_hop_tail_entities = get_executed_entities(res, reverse_entity_dict, name_dict)
                        print("previous_hop_tail_entities: ", previous_hop_tail_entities)
                        rels = process_subsequent_hop(t_response_backup[0], previous_hop_tail_entities, gold_relation=None, verbose=False)
                        last_relation = rels['last_relation'].replace(' ,', ',')
                        candidate_relation = convert_relation_list(rels['candidate_relations'])
                        
                        # 计算候选关系的分数并排序
                        print("Computing relation scores...")
                        relation_scores = calculate_candidate_scores(t_response_backup, t_probability, candidate_relation, model, tokenizer)
                        print(f"Relation scores #{len(relation_scores)}:", relation_scores)
                        # 取前40个
                        candidate_relation_topk = [rel for rel, score in relation_scores[:40]]
                        # print("candidate_relation_topk:",candidate_relation_topk)
                        candidate_relation_topk_str = '|'.join(list(set(candidate_relation_topk)))
                        print(f"Candidate relations #{len(candidate_relation_topk)}: ", candidate_relation_topk)

                        res_ = res.replace(' ,', ',')
                        reflect_prompt_generation = reflection_finetuning_prompt(question,ent,res_,candidate_relation_topk_str)
                        # print("Reflect_prompt: ", reflect_prompt_generation)
                        # reflect_prompt_generation = reflection_finetuning_prompt(question,ent,res,candidate_relation_top40)
                        reflect_wrapped_prompt = wrap_prompt(instruction + reflect_prompt_generation)
                        initial_reflect_response_vector = reflect_model.chat(reflect_wrapped_prompt)
                        print("Mid reflect_response_vector:", initial_reflect_response_vector)
                        initial_reflect_response = extract_response(initial_reflect_response_vector)
                        print("Mid reflect rel:", initial_reflect_response)
                        print("Last relation:", last_relation)
                        initial_reflect_response = [x.replace(',', ' ,') for x in initial_reflect_response] # Only for actor llama2-7b
                        last_relation = last_relation.replace(',', ' ,') # Only for actor llama2-7b
                        t_response_backup_ = []
                        for value in initial_reflect_response:
                            t_response_backup_.append(t_response_backup[0].replace(last_relation, value))
                        print("Mid reflect response:", t_response_backup_)
                        t_response = t_response_backup_
                        t_response = filter_non_executable_without_score(t_response, reverse_entity_dict, name_dict)
                        print("Mid reflect filtered response:", t_response)
                    except:
                        print("can't retrieve rels")
                        pass

                    # t_response = process_intermediate_non_executable_(t_response_backup, all_relations, k,model,tokenizer)

                    # print("Compared results:\n", "\n".join(t_response))
                    # print("Checking whether the generation results are executable...")
                    # t_response = filter_non_executable_without_score(t_response, reverse_entity_dict, name_dict)
                    # if t_response != []:
                    #     print("The executable results:\n", "\n".join(t_response))
                    # else:
                    #     print("No executable results.")
                # if flag==1 (EOS probability small), continue looping
                print("determine_EOS:", determine_EOS(t_response, t_probability))
                if determine_EOS(t_response, t_probability) == 1: # 1. 只有EOS， 2. EOS和可执行，如果p(eos)>p(l_excutable)，则determine_EOS(t_response, t_probability)=0
                    tmp_response += t_response
                # if flag==0 (EOS probability big), stop adding t_response to the next loop
                else:
                    last_response.append(res)    # 如果结束循环，直接用上一跳的lf
            mid_response = list(filter(lambda x: x != "[ EOS ]", tmp_response))  # 滤掉EOS的过程
            print("Mid Response:", mid_response)
        print("The generation ends for entity " + ent + ".\n")
        # print("Last Response:", last_response)
        response_one_entity = list(set(last_response))
        if last_response!=[]:
            print("The path-level logical form for "+ent+" is:\n", "\n".join(response_one_entity))
        if response_one_entity != []:
            response_one_question.append(response_one_entity)
              
    combined_paths = ['\n'.join(item) for item in itertools.product(*response_one_question)]
    union_prompts = []

    # final response
    prompt_assembly=prompt_template_assembly.replace("(**question**)",question)
    prompt_assembly=prompt_assembly.replace("(**all topic entities**)",",".join(topic_entities_list))
    prompt_assembly_for_replacement=prompt_assembly
    for path in combined_paths:
        prompt_assembly = prompt_assembly_for_replacement.replace("(**path-level logical forms**)", path)
        union_prompts.append(prompt_assembly)
    final_logical_forms = []
    print("Performing assembly for the final logical form...")
    for prompt in union_prompts:
        wrapped_prompt = wrap_prompt(instruction + prompt)
        final_response_vector = actor_model.chat(wrapped_prompt)
        final_response = extract_response(final_response_vector)
        final_logical_forms += final_response
    print("The final logical form is:\n","\n".join(final_logical_forms))
    final_logical_forms = list(set(final_logical_forms))

    return final_logical_forms

# ## 方法三：reflec w/ reason 
# def response_with_question(question, topic_entity_dict, actor_model, reflect_model, model, tokenizer):

#     name_dict = load_json(str(NAMEDICT))  # noqa: F811
#     map_data = {}
#     for entity_id, entity_name in name_dict.items():
#         map_data[entity_name] = entity_id
        
#     prompt_template_generation = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entitiy: (**a single topic entity**), and the premise : (**previous-hop logical form**). \nYou need to perform the following task.\ntask 1: You are asked to generate logical form based on the question, the start entitiy and the given premise.   \n"
#     # prompt_generation_for_replacement = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entitiy: (**a single topic entity**), and the premise : (**previous-hop logical form**) [ CLS ]. \nYou need to perform the following task.\ntask 1: You are asked to generate logical form based on the question, the start entitiy and the given premise.   \n"
#     # replace (**question**),(**all topic entities**),(**path-level logical forms**)
#     prompt_template_assembly = "\nYou're an expert in Knowledge Graph Question Answering. Now I have a question: (**question**), the start entities: (**all topic entities**), and the Premises: \n(**path-level logical forms**). \nYou need to perform the following task.\ntask 1: You are asked to generate the final logical form based on the question, the start entities, and the given Premises.      \n"
#     instruction = "Please follow the instructions.\n"
#     topic_entities_list = list(topic_entity_dict.values())
#     print("topic_entities_list: ", topic_entities_list)
#     reverse_entity_dict = {}
#     for key, value in topic_entity_dict.items():
#         reverse_entity_dict[value] = key
        
#     response_one_question = []
#     # hop-wise generation
#     for ent in topic_entities_list:
#         print("\nStep-wise generating logical forms for entity "+ent+"...")
#         # prompt for generation
#         prompt_generation = prompt_template_generation.replace("(**question**)", question)
#         prompt_generation = prompt_generation.replace("(**a single topic entity**)", ent)
#         prompt_generation_for_replacement = prompt_generation.replace("(**previous-hop logical form**)", "(**previous-hop logical form**) [ CLS ]")
#         prompt_generation = prompt_generation.replace("(**previous-hop logical form**)", "[ CLS ]")
#         # print("prompt_generation:", prompt_generation)
#         wrapped_prompt = wrap_prompt(instruction + prompt_generation)
#         # print("wrapped_prompt:", wrapped_prompt)
#         initial_response_vector = actor_model.chat(wrapped_prompt)
#         initial_response = extract_response(initial_response_vector)
#         initial_probability = extract_probability(initial_response_vector)
#         for m in range(len(initial_response)):
#             initial_response[m] = correct_entity_for_logical_form(prompt_generation, initial_response[m])
#         print("Initial Response:", initial_response)
#         print("Initial Probability:", initial_probability)
#         # print("LLM generating for the first hop:\n", "\n".join(initial_response))
#         initial_response_backup = initial_response
#         # print("Initial Response backup:", initial_response_backup)
#         print("Checking whether executable......")
#         initial_response, initial_probability_backup = filter_non_executable(initial_response, initial_probability,
#                                                                         reverse_entity_dict, {})
        
#         print("Initial filtered:",initial_response)
#         # 初始提取出可执行的logical form,如果逻辑形式可以执行
#         head_entity_id = reverse_entity_dict[ent]

#         if initial_response != []:
#             print("The executable results:\n", "\n".join(initial_response))
#         else:
#             print("First-hop No executable results!!!!!!!!!!!!!!")
#             print("Comparing with all relations in Freebase Knowledge Base...")
#             rels = process_first_hop(initial_response_backup[0], head_entity_id, gold_relation=None, verbose=False)  # 应该是initial_response_backup
#             # 进行验证
#             last_relation = rels['last_relation'].replace(' ,', ',')
#             candidate_relation = convert_relation_list(rels['candidate_relations'])
            
#             # 计算候选关系的分数并排序
#             print("Computing relation scores...")
#             relation_scores = calculate_candidate_scores(initial_response_backup, initial_probability, candidate_relation, model, tokenizer)
#             print(f"Relation scores #{len(relation_scores)}:",relation_scores)
#             # 取前40个
#             candidate_relation_topk = [rel for rel, score in relation_scores[:40]]
#             # print("candidate_relation_topk:",candidate_relation_topk)
#             candidate_relation_topk_str = '|'.join(list(set(candidate_relation_topk)))
#             print(f"Candidate relations #{len(candidate_relation_topk)}: ", candidate_relation_topk_str)
            
#             reflect_prompt_generation = reflection_reason_finetuning_prompt(question, ent, "[CLS]", candidate_relation_topk_str)
#             reflect_wrapped_prompt = wrap_prompt(instruction + reflect_prompt_generation)
#             # print("reflect_wrapped_prompt:", reflect_wrapped_prompt)
#             initial_reflect_response_vector = reflect_model.chat(reflect_wrapped_prompt)
#             print("Initial Reflect reason response:", initial_reflect_response_vector)
            
#             initial_reflect_response = extract_reason_response(initial_reflect_response_vector)
#             initial_reflect_response = [x.replace(',', ' ,') for x in initial_reflect_response] # Only for actor llama2-7b
#             last_relation = last_relation.replace(',', ' ,') # Only for actor llama2-7b
#             print("Initial reflect replaced:", initial_reflect_response)
#             print("Last relation:", last_relation)
#             initial_response_backup_ = []
#             for value in initial_reflect_response:
#                 initial_response_backup_.append(initial_response_backup[0].replace(last_relation,value))
#             initial_response = initial_response_backup_
#             print("Initial reflect response: ", initial_response)
#             initial_response = filter_non_executable_without_score(initial_response, reverse_entity_dict, name_dict)
#             initial_response = list(dict.fromkeys(initial_response)) # 去重
#             print("Initial reflect filtered response: ", initial_response)

#         # mid hop
#         mid_response = initial_response
#         last_response = []  # get last paths to assemble logical forms
#         count = 0

#         # end: (1) [EOS] is the only output (2) max loop=3
#         while mid_response != []:
#             print("Count:", count, ".\n")
#             if count >= 3:
#                 last_response += mid_response
#                 break
#             count += 1
            
#             tmp_response = []
#             for res in mid_response:
#                 replaced_prompt = prompt_generation_for_replacement.replace("(**previous-hop logical form**)", res)
#                 # print("replaced_prompt: ", replaced_prompt)
#                 wrapped_prompt = wrap_prompt(instruction + replaced_prompt)
#                 t_response_vector = actor_model.chat(wrapped_prompt)
#                 t_response = extract_response(t_response_vector)
#                 t_probability = extract_probability(t_response_vector)
#                 print("Mid ini_response: ", t_response)
#                 print("Mid ini_probability: ", t_probability)
#                 for m in range(len(t_response)):
#                     t_response[m] = correct_entity_for_logical_form(replaced_prompt, t_response[m])
#                 # print("LLM generating for the "+number_mapping[str(count)]+" hop:\n","\n".join(t_response))
#                 t_response_backup = t_response
#                 print("Checking whether the generation results are executable...")
#                 t_response, t_probability_backup = filter_non_executable(t_response, t_probability, reverse_entity_dict, {})

#                 if t_response != []:
#                     print("The mid—hop executable results:\n", "\n".join(t_response))
#                 else:
#                     print("Mid-hop No executable results!!!!!!!!!!!!!!")
#                     print("Comparing with all relations in Freebase Knowledge Base...")
#                     try:
#                         # previous_hop_tail_entities = get_executed_entities(res, head_entity_id, name_dict)
#                         previous_hop_tail_entities = get_executed_entities(res, reverse_entity_dict, name_dict)
#                         print("previous_hop_tail_entities: ", previous_hop_tail_entities)
#                         rels = process_subsequent_hop(t_response_backup[0], previous_hop_tail_entities, gold_relation=None, verbose=False)
#                         last_relation = rels['last_relation'].replace(' ,', ',')
#                         candidate_relation = convert_relation_list(rels['candidate_relations'])
                        
#                         # 计算候选关系的分数并排序
#                         print("Computing relation scores...")
#                         relation_scores = calculate_candidate_scores(t_response_backup, t_probability, candidate_relation, model, tokenizer)
#                         print(f"Relation scores #{len(relation_scores)}:", relation_scores)
#                         # 取前40个
#                         candidate_relation_topk = [rel for rel, score in relation_scores[:40]]
#                         # print("candidate_relation_topk:",candidate_relation_topk)
#                         candidate_relation_topk_str = '|'.join(list(set(candidate_relation_topk)))
#                         print(f"Candidate relations #{len(candidate_relation_topk)}: ", candidate_relation_topk_str)

#                         res_ = res.replace(' ,', ',')
#                         reflect_prompt_generation = reflection_reason_finetuning_prompt(question,ent,res_,candidate_relation_topk_str)
#                         # print("Reflect_prompt: ", reflect_prompt_generation)
#                         # reflect_prompt_generation = reflection_finetuning_prompt(question,ent,res,candidate_relation_top40)
#                         reflect_wrapped_prompt = wrap_prompt(instruction + reflect_prompt_generation)
#                         initial_reflect_response_vector = reflect_model.chat(reflect_wrapped_prompt)
#                         print("Mid reflect_response_vector:", initial_reflect_response_vector)
#                         initial_reflect_response = extract_reason_response(initial_reflect_response_vector)
#                         print("Mid reflect rel:", initial_reflect_response)
#                         # print("Last relation:", last_relation)
#                         initial_reflect_response = [x.replace(',', ' ,') for x in initial_reflect_response] # Only for actor llama2-7b
#                         last_relation = last_relation.replace(',', ' ,') # Only for actor llama2-7b
#                         t_response_backup_ = []
#                         for value in initial_reflect_response:
#                             t_response_backup_.append(t_response_backup[0].replace(last_relation, value))
#                         print("Mid reflect response:", t_response_backup_)
#                         t_response = t_response_backup_
#                         t_response = filter_non_executable_without_score(t_response, reverse_entity_dict, name_dict)
#                         print("Mid reflect filtered response:", t_response)
#                     except:
#                         print("can't retrieve rels")
#                         pass

#                     # t_response = process_intermediate_non_executable_(t_response_backup, all_relations, k,model,tokenizer)

#                     # print("Compared results:\n", "\n".join(t_response))
#                     # print("Checking whether the generation results are executable...")
#                     # t_response = filter_non_executable_without_score(t_response, reverse_entity_dict, name_dict)
#                     # if t_response != []:
#                     #     print("The executable results:\n", "\n".join(t_response))
#                     # else:
#                     #     print("No executable results.")
#                 # if flag==1 (EOS probability small), continue looping
#                 print("determine_EOS:", determine_EOS(t_response, t_probability))
#                 if determine_EOS(t_response, t_probability) == 1: # 1. 只有EOS， 2. EOS和可执行，如果p(eos)>p(l_excutable)，则determine_EOS(t_response, t_probability)=0
#                     tmp_response += t_response
#                 # if flag==0 (EOS probability big), stop adding t_response to the next loop
#                 else:
#                     last_response.append(res)    # 如果结束循环，直接用上一跳的lf
#             mid_response = list(filter(lambda x: x != "[ EOS ]", tmp_response))  # 滤掉EOS的过程
#             print("Mid Response:", mid_response)
#         print("The generation ends for entity " + ent + ".\n")
#         # print("Last Response:", last_response)
#         response_one_entity = list(set(last_response))
#         if last_response!=[]:
#             print("The path-level logical form for "+ent+" is:\n", "\n".join(response_one_entity))
#         if response_one_entity != []:
#             response_one_question.append(response_one_entity)
              
#     combined_paths = ['\n'.join(item) for item in itertools.product(*response_one_question)]
#     union_prompts = []

#     # final response
#     prompt_assembly=prompt_template_assembly.replace("(**question**)",question)
#     prompt_assembly=prompt_assembly.replace("(**all topic entities**)",",".join(topic_entities_list))
#     prompt_assembly_for_replacement=prompt_assembly
#     for path in combined_paths:
#         prompt_assembly = prompt_assembly_for_replacement.replace("(**path-level logical forms**)", path)
#         union_prompts.append(prompt_assembly)
#     final_logical_forms = []
#     print("Performing assembly for the final logical form...")
#     for prompt in union_prompts:
#         wrapped_prompt = wrap_prompt(instruction + prompt)
#         final_response_vector = actor_model.chat(wrapped_prompt)
#         final_response = extract_response(final_response_vector)
#         final_logical_forms += final_response
#     print("The final logical form is:\n","\n".join(final_logical_forms))
#     final_logical_forms = list(set(final_logical_forms))

#     return final_logical_forms


def generate_res_meta_modify_KB(data, actor_model, reflect_model, model, tokenizer, output_path):
    interrupt_num = 0 # 可以设置为从哪个索引开始处理
    output_entries = []
    with open(output_path, 'a', encoding="UTF-8") as file:
        for i in range(interrupt_num, len(data)):
        # for i in range(interrupt_num, 1922):
            print("predicting:", i, "/", len(data))
            
            question = data[i]["question"]
            topic_entity_dict = data[i]["map_data"]
            
            print("*"*20)
            print("Question:", question)
            print("Topic entities:", topic_entity_dict)
            
            # 调用新的response_with_question函数
            final_logical_forms = response_with_question(
                question, 
                topic_entity_dict, 
                actor_model, 
                reflect_model, 
                model, 
                tokenizer
            )
            
            print("Final Logical Forms:", final_logical_forms)
            
            entry = {
                "index": i, 
                "question": question, 
                "predict_logical_form": final_logical_forms,
                "label_logical_form": data[i]["label"]
            }
            output_entries.append(entry)
            json.dump(entry, file)
            file.write("\n")
            file.flush()
    
    return output_entries
