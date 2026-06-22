# Repository for ss25.2.1/team303
This is the repository for you solution. You can modify this README file any way you see fit.

**Topic:** SS25 Assignment 2.1: Compute Blood Types

# This is old summary! Please see solution_summary.pdf!
# Bayesien Neural Network

# Install requirements :

### requirements are below:

```python
python = 3.8 
matplotlib==3.7.2
networkx==3.1
numpy==1.24.3
pgmpy==0.1.26
PyYAML==6.0.2
```

# How to use code:

### Step1: change config_yaml.yaml

*input_folder: problems folder*

*output_folder: solutions made by code*

*reference_folder: ground truth*

```python
input_folder:
  './example-problems'
output_folder:
  './example-solutions_sy'
reference_folder:
  './example-solutions'

North Wumponia:
  type: [0.5,0.25,0.25]
South Wumponia:
  type: [0.15,0.55,0.30]

swap: [0.8,0.2] #falsh,true
```

### step2: run main.py

run this code can generate a solution folder(named as output_folder above)

```python

python main.py
```

### step3: run solution_check.py

it automatedly check the correct solutions and generated solutions

```jsx
python solution_check.py
```

notice: i change this part code of solution_check.py, so users don’t need type path any more,

```python
if __name__ == '__main__':
    import sys
    import yaml

    # if len(sys.argv) != 3:
    #     print('Usage: python3 solution_check.py path/to/reference/solutions path/to/your/solutions')
    #     sys.exit()
    #
    # compare_directories(Path(sys.argv[1]), Path(sys.argv[2]))

    with open('config_yaml.yaml', 'r') as file:
        config_yaml = yaml.safe_load(file)

    output_folder = Path(config_yaml['output_folder'])  # 输出文件夹
    reference_folder = Path(config_yaml['reference_folder'])

    compare_directories(Path(reference_folder), Path(output_folder))
```

# **Process of the method**

assignment-main/
├─ config.py
├─ data_loader.py     
├─ [bnn.py](http://bnn.py) 
├─ main[.](http://run.py/)py          

# Core Ideas

## 1. Problem describe:

***blood-type test*** – A single person’s sample is typed, and the laboratory reports that individual’s ABO group (A, B, AB, or O). In the assignment this test is declared 100 % accurate, so the result can be treated as certain evidence about that person’s blood type. 69e902b6-1e40-4bbf-b7a4…

***mixed-blood-type test*** – Blood from two named individuals is first combined; the lab then types the mixture and reports the overall antigen pattern. If the two people have different types (e.g., A and B), the mixture is reported as AB because both antigens are present; if they share the same type, that type is reported. The outcome therefore conflates their information, leaving their individual blood types ambiguous whenever they differ. 69e902b6-1e40-4bbf-b7a4…

***pair-blood-type test*** – Two separate samples are submitted together, and the laboratory issues two blood-type results. While each type is measured correctly, there is a 20 % chance the lab swaps the labels, so result 1 may belong to person 2 and result 2 to person 1. Consequently, any inference must account for this 1-in-5 possibility that the two reported types have been exchanged.

## 2. Problem solve:

### 2.1 create node and edge

Every node has 6 values, which are ***genotype***. And every node with test result is followed by a ***phenotype node.*** 

```python
cpt_g2p = np.array([   
            [1,1,0,0,0,0],
            [0,0,1,1,0,0],
            [0,0,0,0,1,0],
            [0,0,0,0,0,1],
        ])
        
# row label is phenotype
# colum label is genotype
```

![image.png](Bayesien%20Neural%20Network%201ec11ea757fa80c39de7c6937c9b4227/f29011e5-ef2a-4d55-89bf-4777e0b1e6a3.png)

### 2.2 blood test

Create a child node named ***Bloodtype-person*** for tested person.

```python
cpt_blood = np.array([
            [1,0,0,0],
            [0,1,0,0],
            [0,0,1,0],
            [0,0,0,1]
        ])
 
# row label is phenotype
# colum label is phenotype 
```

![image.png](Bayesien%20Neural%20Network%201ec11ea757fa80c39de7c6937c9b4227/image.png)

### 2.3 Mixed blood test

Create a child node named ***Bloodtype-person*** for tested person.

```python
cpt_mixed = np.array
([
[1,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0],
[0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,0],
[0,1,1,0,1,0,1,0,1,1,1,1,0,0,1,0],
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        ])
 
#row label is phenotype
#colum label is phenotype for two
```

![image.png](Bayesien%20Neural%20Network%201ec11ea757fa80c39de7c6937c9b4227/image_1.png)

### 2.4 Pair blood test

Create a ***swap*** node for this test result. Each result node’s evidence is [first person, second person, swap], so the size of cpt is 4x32

 Notice: the ***yellow*** line means first person for child node. So two child node has same cpt. 

```python
cpt_pair = np.array([
            [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0,
             0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            # B  行
            [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0,
             0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            # AB 行
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
             1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            # O  行
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1,
             0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1]
        ])
```

![image.png](Bayesien%20Neural%20Network%201ec11ea757fa80c39de7c6937c9b4227/image_2.png)






