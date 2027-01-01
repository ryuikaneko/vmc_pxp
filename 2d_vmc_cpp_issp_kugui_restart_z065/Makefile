# Kugui: load the GNU Cray programming environment (PrgEnv-gnu)
# before building. Use MPICXX=mpicxx for a non-Cray MPI toolchain.
MPICXX    ?= CC
EIGEN_INC ?= $(HOME)/local/include/eigen3

# Let the Cray wrapper choose the compute-node CPU target.
CXXFLAGS  ?= -O3 -DNDEBUG -std=c++17 -Wall -Wextra
LDLIBS    ?= -lstdc++fs -lz

TARGET = code_vmc_2d_cdw
SRC    = code_vmc_2d_cdw.cpp

.PHONY: all clean check info
.DELETE_ON_ERROR:

all: $(TARGET)

check:
	@command -v "$(MPICXX)" >/dev/null 2>&1 || \
		{ echo "Error: $(MPICXX) was not found. On Kugui, load PrgEnv-gnu first." >&2; exit 1; }
	@"$(MPICXX)" --version >/dev/null || \
		{ echo "Error: $(MPICXX) cannot start its compiler. Check module list and PrgEnv-gnu." >&2; exit 1; }
	@test -f "$(EIGEN_INC)/Eigen/Dense" || \
		{ echo "Error: $(EIGEN_INC)/Eigen/Dense was not found." >&2; exit 1; }
	@echo "MPI compiler : $$(command -v "$(MPICXX)")"
	@echo "Eigen include: $(EIGEN_INC)"

$(TARGET): $(SRC) Makefile | check
	"$(MPICXX)" $(CPPFLAGS) $(CXXFLAGS) -I"$(EIGEN_INC)" $(LDFLAGS) "$<" -o "$@" $(LDLIBS)

info: check
	@echo "MPICXX    = $(MPICXX)"
	@echo "EIGEN_INC = $(EIGEN_INC)"
	@echo "CXXFLAGS  = $(CXXFLAGS)"
	@echo "LDLIBS    = $(LDLIBS)"
	@"$(MPICXX)" --version

clean:
	rm -f "$(TARGET)"
