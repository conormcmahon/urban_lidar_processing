We are building a package to process point cloud LiDAR data in cities for multiple applications related to urban ecology. Specific use cases include:

1. Feature inputs to tree classifiers
2. Basic data products to export to other users (CHM, LAI data, etc)
3. Extracting LiDAR-derived structural information on wildlife habitat

Code will be written to be easily extensible to new cities and optimized for computational efficiency. 
We anticipate the code being run on a range of different machines with different hardware resources. When possible we will try to implement user options to control number of parallel workers and whether to use a GPU. 

