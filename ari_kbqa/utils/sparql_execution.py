from collections import defaultdict
from typing import List, Tuple
from SPARQLWrapper import SPARQLWrapper, JSON
import json
import urllib
from pathlib import Path
from tqdm import tqdm
from ari_kbqa.utils.config_ import FREEBASE_ODBC_PORT, FREEBASE_SPARQL_WRAPPER_URL
import pyodbc

sparql = SPARQLWrapper(FREEBASE_SPARQL_WRAPPER_URL)
sparql.setReturnFormat(JSON)
path = str(Path(__file__).parent.absolute())
odbc_conn = None


def initialize_odbc_connection():
    global odbc_conn
    odbc_conn = pyodbc.connect(
        f'DRIVER={path}/lib/virtodbc.so;Host=localhost:{FREEBASE_ODBC_PORT};UID=dba;PWD=dba'
    )
    odbc_conn.setdecoding(pyodbc.SQL_CHAR, encoding='utf8')
    odbc_conn.setdecoding(pyodbc.SQL_WCHAR, encoding='utf8')
    odbc_conn.setencoding(encoding='utf8')
    odbc_conn.timeout = 10
    print('Freebase Virtuoso ODBC connected')


# find entity name accoring to entity id, label=entity name
def get_label_with_odbc(entity: str) -> str:
    """Get the label of an entity in Freebase"""

    # build connection
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()

    query = ("""SPARQL
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX ns: <http://rdf.freebase.com/ns/> 
        SELECT (?x0 AS ?label) WHERE {
        SELECT DISTINCT ?x0  WHERE {
        """
             'ns:' + entity + ' rdfs:label ?x0 . '
                              """
                              FILTER (langMatches( lang(?x0), "EN" ) )
                               }
                               }
                               """)

    # query = query.replace("\n"," ")
    # print(query)
    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
            rtn = []
            for row in rows:
                rtn.append(row[0])

            if len(rtn) != 0:
                return rtn[0]
            else:
                return None
    except Exception:
        # print(f"Query Execution Failed:{query}")
        pass
        return None

def get_relation_with_odbc(entity):
    # build connection
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()

    relations = set()

    query = ("""SPARQL
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX : <http://rdf.freebase.com/ns/> 
            SELECT (?x0 AS ?value) WHERE {
            SELECT DISTINCT ?x0  WHERE {
            """
             '{ ?x1 ?x0 ' + ':' + entity + ' }'
             + ' UNION '
             + '{ :' + entity + ' ?x0 ?x1 ' + '}'
                                              """
         FILTER regex(?x0, "http://rdf.freebase.com/ns/")
         }
         }
         """)

    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
    except Exception:
        # print(f"Query Execution Failed:{query}")
        exit(0)

    for row in rows:
        relations.add(row[0].replace('http://rdf.freebase.com/ns/', ''))
    relations = list(relations)
    return relations

# tail dict search, in: ???->entity
def get_in_relations_with_odbc(entity: str) -> str:
    # build connection
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()

    in_relations = set()

    query1 = ("""SPARQL
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX : <http://rdf.freebase.com/ns/> 
            SELECT (?x0 AS ?value) WHERE {
            SELECT DISTINCT ?x0  WHERE {
            """
              '?x1 ?x0 ' + ':' + entity + '. '
                                          """
     FILTER regex(?x0, "http://rdf.freebase.com/ns/")
     }
     }
     """)
    # print(query1)

    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query1)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
    except Exception:
        # print(f"Query Execution Failed:{query1}")
        exit(0)

    for row in rows:
        in_relations.add(row[0].replace('http://rdf.freebase.com/ns/', ''))
    in_relations = list(in_relations)
    return in_relations

# head dict search, out: entity->???
def get_out_relations_with_odbc(entity: str) -> str:
    # build connection
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()

    out_relations = set()

    query2 = ("""SPARQL
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX : <http://rdf.freebase.com/ns/> 
        SELECT (?x0 AS ?value) WHERE {
        SELECT DISTINCT ?x0  WHERE {
        """
              ':' + entity + ' ?x0 ?x1 . '
                             """
    FILTER regex(?x0, "http://rdf.freebase.com/ns/")
    }
    }
    """)
    # print(query2)

    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query2)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
    except Exception:
        # print(f"Query Execution Failed:{query2}")
        exit(0)

    for row in rows:
        out_relations.add(row[0].replace('http://rdf.freebase.com/ns/', ''))
    out_relations = list(out_relations)
    return out_relations

# tail_relation_dict search, in: ???->relation->entity
def get_in_entities_with_odbc(entity, relation):
    # build connection
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()

    in_entities = set()

    # query1 = ("""SPARQL
    #         PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    #         PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    #         PREFIX : <http://rdf.freebase.com/ns/>
    #         SELECT DISTINCT ?x0  WHERE {
    #         """
    #           '?x0 ns:' + relation +" ns:"+ entity + '. '
    #                                        """
    #   FILTER regex(?x0, "http://rdf.freebase.com/ns/")
    #   }
    #   }
    #   """)
    query1=("""SPARQL
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX ns: <http://rdf.freebase.com/ns/> 
            SELECT DISTINCT ?x0 WHERE {
                ?x0 ns:"""+relation+" ns:"+entity+ " .\n"+
            """
                FILTER regex(str(?x0), "^http://rdf.freebase.com/ns/")
            }
      """)
    # print(query1)

    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query1)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
    except Exception as e:
        # print(f"Query Execution Failed:{query1}")
        print(e)
        exit(0)

    for row in rows:
        in_entities.add(row[0].replace('http://rdf.freebase.com/ns/', ''))
    in_entities = list(in_entities)
    return in_entities

# tail_relation_dict search, out: entity->relation->???
def get_out_entities_with_odbc(entity, relation):
    # build connection
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()

    out_entities = set()

    # query1 = ("""SPARQL
    #         PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    #         PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    #         PREFIX : <http://rdf.freebase.com/ns/>
    #         SELECT DISTINCT ?x0  WHERE {
    #         """
    #           '?x0 ns:' + relation +" ns:"+ entity + '. '
    #                                        """
    #   FILTER regex(?x0, "http://rdf.freebase.com/ns/")
    #   }
    #   }
    #   """)
    query1=("""SPARQL
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX ns: <http://rdf.freebase.com/ns/> 
            SELECT DISTINCT ?x0 WHERE {
                ns:"""+entity+" ns:"+relation+ " ?x0 .\n"+
            """
                FILTER regex(str(?x0), "^http://rdf.freebase.com/ns/")
            }""")
    # print(query1)

    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query1)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
    except Exception as e:
        # print(f"Query Execution Failed:{query1}")
        print(e)
        exit(0)

    for row in rows:
        out_entities.add(row[0].replace('http://rdf.freebase.com/ns/', ''))
    out_entities = list(out_entities)
    return out_entities


def execute_query_with_odbc(query: str) -> List[str]:
    global odbc_conn
    if odbc_conn == None:
        initialize_odbc_connection()
    # print('successfully connnected to Freebase ODBC')
    result_set = set()
    query2 = "SPARQL " + query
    try:
        with odbc_conn.cursor() as cursor:
            cursor.execute(query2)
            # rows = cursor.fetchall()
            rows = cursor.fetchmany(10000)
            for row in rows:
                result_set.add(row[0])
    except Exception as e:
        print("error:", e)
        pass
        # print(f"Query Execution Failed:{query2}")
        # exit(0)

    # for row in rows:
    #     result_set.add(row[0])
    return result_set