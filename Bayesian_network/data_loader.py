
import json
from collections import defaultdict



def clean_relations(relations):

    relations = list(set(relations))

    return relations


class data_loader:
    def __init__(self,data):
        self.data = data

        self.cal_relations()
        self.cal_test()
        self.cal_quries()

    def cal_relations(self):
        relations = []
        for dict in self.data["family-tree"]:
            relation = (dict['subject'], dict['object'])
            relations.append(relation)

        relations = clean_relations(relations)  # 去重
        self.relations = relations

    def cal_test(self):
        relations_test = []
        test_results = {}
        test_to_persons = []

        for dict in self.data["test-results"]:
            if dict['type'] == 'bloodtype-test':
                tuple = (dict['person'], 'blood_' + dict['person'])
                relations_test.append(tuple)

                test_results[tuple[1]] = dict['result']  # inference
                tuple1 = ((tuple[0],), tuple[1])
                test_to_persons.append(tuple1)

            elif dict['type'] == "mixed-bloodtype-test":
                tuple1 = (dict['person-1'], 'mixed_' + dict['person-1'] + '_' + dict['person-2'])
                tuple2 = (dict['person-2'], 'mixed_' + dict['person-1'] + '_' + dict['person-2'])

                tuple = ((dict['person-1'], dict['person-2']), 'mixed_' + dict['person-1'] + '_' + dict['person-2'])

                relations_test.append(tuple1)
                relations_test.append(tuple2)

                test_to_persons.append(tuple)

                test_results[tuple1[1]] = dict['result']


            elif dict['type'] == "pair-bloodtype-test":
                tuple1 = (dict['person-1'], 'pair_' + dict['person-1'] + '_' + dict['person-2'] + '_r1')
                tuple2 = (dict['person-2'], 'pair_' + dict['person-1'] + '_' + dict['person-2'] + '_r1')
                tuple3 = (dict['person-1'], 'pair_' + dict['person-1'] + '_' + dict['person-2'] + '_r2')
                tuple4 = (dict['person-2'], 'pair_' + dict['person-1'] + '_' + dict['person-2'] + '_r2')
                tuple5 = ('swap_' + 'p_' + dict['person-1'] + '_' + dict['person-2'], tuple1[1])
                tuple6 = ('swap_' + 'p_' + dict['person-1'] + '_' + dict['person-2'], tuple3[1])

                tuple7 = ((tuple1[0], tuple2[0], tuple5[0]), tuple1[1])
                tuple8 = ((tuple2[0], tuple1[0], tuple5[0]), tuple3[1])

                relations_test.append(tuple1)
                relations_test.append(tuple2)
                relations_test.append(tuple3)
                relations_test.append(tuple4)
                relations_test.append(tuple5)
                relations_test.append(tuple6)

                test_results[tuple1[1]] = dict['result-1']
                test_results[tuple3[1]] = dict['result-2']

                test_to_persons.append(tuple7)
                test_to_persons.append(tuple8)

        type2num = {
            'A': 0,
            'B': 1,
            'AB': 2,
            'O': 3,
        }

        for key, value in test_results.items():
            test_results[key] = type2num[value]

        self.relations_test = relations_test
        self.test_results = test_results
        self.test_to_persons = test_to_persons



    def cal_quries(self):
        quries = []

        for dict in self.data["queries"]:
            quries.append(dict['person'])




def load_data(data):
    relations = []
    for dict in data["family-tree"]:
        relation = (dict['subject'],dict['object'])
        relations.append(relation)

    relations = clean_relations(relations) # 去重


    relations_test = []
    test_results= {}
    test_to_persons = []
    relations_g2p = []

    for dict in data["test-results"]:
        if dict['type'] == 'bloodtype-test':
            tuple = ('p_'+dict['person'], 'blood_' + dict['person'])
            relations_test.append(tuple)



            test_results[tuple[1]] = dict['result'] #inference
            tuple1 = ((tuple[0],),tuple[1])
            test_to_persons.append(tuple1)

            tuple_p = (dict['person'], tuple[0])
            relations_g2p.append(tuple_p)

        elif dict['type'] == "mixed-bloodtype-test":
            tuple1 = ('p_'+dict['person-1'], 'mixed_' + dict['person-1'] + '_' + dict['person-2'])
            tuple2 = ('p_'+dict['person-2'], 'mixed_' + dict['person-1'] + '_' + dict['person-2'])

            tuple =  ((tuple1[0],tuple2[0]), 'mixed_' + dict['person-1'] + '_' + dict['person-2'])

            relations_test.append(tuple1)
            relations_test.append(tuple2)

            test_to_persons.append(tuple)

            test_results[tuple1[1]] = dict['result']

            tuple_p1 = (dict['person-1'],tuple1[0])
            tuple_p2 = (dict['person-2'],tuple2[0])
            relations_g2p.append(tuple_p1)
            relations_g2p.append(tuple_p2)


        elif dict['type'] == "pair-bloodtype-test":
            tuple1 = ('p_'+dict['person-1'], 'pair_' + dict['person-1'] + '_' + dict['person-2']+'_r1')
            tuple2 = ('p_'+dict['person-2'], 'pair_' + dict['person-1'] + '_' + dict['person-2']+'_r1')
            tuple3 = ('p_'+dict['person-1'], 'pair_' + dict['person-1'] + '_' + dict['person-2'] + '_r2')
            tuple4 = ('p_'+dict['person-2'], 'pair_' + dict['person-1'] + '_' + dict['person-2'] + '_r2')
            tuple5 = ('swap_'+ 'p_'+ dict['person-1'] + '_' + dict['person-2'],tuple1[1])
            tuple6 = ('swap_'+ 'p_'+ dict['person-1'] + '_' + dict['person-2'],tuple3[1])

            tuple7 = ((tuple1[0],tuple2[0],tuple5[0]),tuple1[1])
            tuple8 = ((tuple2[0],tuple1[0],tuple5[0]),tuple3[1])


            relations_test.append(tuple1)
            relations_test.append(tuple2)
            relations_test.append(tuple3)
            relations_test.append(tuple4)
            relations_test.append(tuple5)
            relations_test.append(tuple6)

            test_results[tuple1[1]] = dict['result-1']
            test_results[tuple3[1]] = dict['result-2']

            test_to_persons.append(tuple7)
            test_to_persons.append(tuple8)

            tuple_p1 = (dict['person-1'],tuple1[0])
            tuple_p2 = (dict['person-2'],tuple2[0])
            relations_g2p.append(tuple_p1)
            relations_g2p.append(tuple_p2)

    type2num = {
        'A': 0,
        'B': 1,
        'AB': 2,
        'O': 3,
    }

    for key, value in test_results.items():
        test_results[key] = type2num[value]



    quries = []

    for dict in data["queries"]:

        quries.append(dict['person'])



    return relations, relations_test, test_results,relations_g2p, test_to_persons,quries


















