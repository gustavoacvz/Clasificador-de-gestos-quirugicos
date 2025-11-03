import os

ROOT_DATASET = None

def return_ucf101(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 101
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'UCF101_frames'
        filename_imglist_train = 'ucf101_rgb_train_split_3.txt'
        filename_imglist_val = 'ucf101_rgb_val_split_3.txt'
        prefix = 'img_{:05d}.jpg'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_hmdb51(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 51
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'HMDB51_frames'
        filename_imglist_train = 'hmdb51_rgb_train_split_1.txt'
        filename_imglist_val = 'hmdb51_rgb_val_split_1.txt'
        prefix = 'img_{:05d}.jpg'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_something(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 174
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'sth-v1-frames'
        filename_imglist_train = 'sth-v1_train.txt'
        filename_imglist_val = 'sth-v1_val.txt'
        prefix = '{:05d}.jpg'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_somethingv2(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 174
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'sth-v2-frames'
        filename_imglist_train = 'sth-v2_train.txt'
        filename_imglist_val = 'sth-v2_val.txt'
        prefix = 'img_{:05d}.png'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_jester(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 27
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'jester_frames'
        filename_imglist_train = 'jester_train.txt'
        filename_imglist_val = 'jester_val.txt'
        prefix = '{:05d}.jpg'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_kinetics(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 400
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'k400_frames'
        filename_imglist_train = 'k400_train_list.txt'
        filename_imglist_val = 'k400_val_list.txt'
        prefix = 'img_{:05d}.png'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_kinetics600(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 600
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'k600_frames'
        filename_imglist_train = 'k600_train.txt'
        filename_imglist_val = 'k600_val.txt'
        prefix = 'img_{:05d}.jpg'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_cocina(modality):
    global ROOT_DATASET
    ROOT_DATASET = 'data/'
    filename_categories = 3
    if modality == 'RGB':
        root_data = ROOT_DATASET + 'cocina_gesto1'
        filename_imglist_train = 'test_rgb.txt'
        filename_imglist_val = 'test_rgb.txt'
        prefix = 'img_{:05d}.jpg'
    else:
        raise NotImplementedError('no such modality:' + modality)
    return filename_categories, filename_imglist_train, filename_imglist_val, root_data, prefix

def return_custom(modality):
    global ROOT_DATASET

    # Definimos la ruta desde la selección del usuario
    ROOT_DATASET = os.environ.get("CUSTOM_DATASET_PATH")
    if not ROOT_DATASET:
        raise RuntimeError("La ruta personalizada no fue establecida en el entorno (CUSTOM_DATASET_PATH).")

    annotations_path = os.path.join(ROOT_DATASET, "annotations", "classes.txt")

    if not os.path.isfile(annotations_path):
        raise FileNotFoundError(f"No se encontró el archivo de clases en: {annotations_path}")

    with open(annotations_path, 'r') as f:
        categories = [line.strip() for line in f if line.strip()]

    n_class = len(categories)
    prefix = 'img_{:05d}.jpg'
    return n_class, None, None, ROOT_DATASET, prefix


def return_dataset(dataset, modality):
    dict_single = {
        'jester': return_jester,
        'something': return_something,
        'somethingv2': return_somethingv2,
        'ucf101': return_ucf101,
        'hmdb51': return_hmdb51,
        'kinetics': return_kinetics,
        'kinetics600': return_kinetics600,
        'cocina': return_cocina,
        'custom': return_custom
    }

    if dataset in dict_single:
        file_categories, file_imglist_train, file_imglist_val, root_data, prefix = dict_single[dataset](modality)
    else:
        raise ValueError('Unknown dataset ' + dataset)

    if file_imglist_train:
        file_imglist_train = os.path.join(ROOT_DATASET, file_imglist_train)
    if file_imglist_val:
        file_imglist_val = os.path.join(ROOT_DATASET, file_imglist_val)

    if isinstance(file_categories, str):
        file_categories = os.path.join(ROOT_DATASET, file_categories)
        with open(file_categories) as f:
            lines = f.readlines()
        categories = [item.rstrip() for item in lines]
    else:
        categories = [None] * file_categories

    n_class = len(categories)
    print(f'{dataset}: {n_class} classes')
    return n_class, file_imglist_train, file_imglist_val, root_data, prefix
